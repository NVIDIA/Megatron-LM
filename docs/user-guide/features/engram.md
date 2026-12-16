{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Engram n-gram memory

<Note>
Engram is experimental. Its flags, checkpoint layout and defaults may change.
</Note>

Engram is a trainable n-gram memory module for a decoder layer. Use it in your own model
through the [standalone module API](engram-module.md), or use the integration in
`pretrain_hybrid.py` and `HybridModel`. At each selected layer, the token IDs of the preceding
n-grams are hashed into large embedding tables. The rows that are looked up are gated against
the hidden state and added to the residual stream before the layer runs. The numerics follow
the official DeepSeek Engram implementation (commit `fb7f84a21f91223715394a33a1dc24bbfb7f788e`)
and the Engram paper v2 (arXiv 2601.07372). The `qwen` variant follows the Qwen per-layer
embedding (PLE) layout. The `deepseek_v41` variant follows the Engram module of DeepSeek-V4.1
as [NVIDIA/Megatron-LM#7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) implements it,
which has no short convolution.

The tables dominate the memory: one table set can hold hundreds of millions of rows. They are
always sharded by rows, and you choose the layout:

- **EP layout** (the default). Rows are sharded over the expert-parallel (EP) group and
  replicated over expert-data-parallel. Lookups use NCCL all-to-alls.
- **DP x CP layout** (`--engram-parallel-size P`). Rows are sharded over `P` consecutive ranks
  of each pipeline stage's data-parallel times context-parallel group, which contains the EP
  group. Each shard is replicated over the remaining ranks. Lookups use NCCL all-to-alls
  by default. Set `--engram-communication-backend symmetric` to enable device-side transfers.

## Quick start

EP layout (a MoE model with EP 8; Engram on layers 2 and 10):

```bash
python pretrain_hybrid.py ... \
    --expert-model-parallel-size 8 \
    --engram-vocab-sizes 129280 129280 --engram-layer-ids 2 10 \
    --engram-variant qwen --engram-eos-token-id 151643 --engram-unigram-vocab-size 151936
```

DP x CP layout with every row owned by one rank of a 128-rank data-parallel group:

```bash
python pretrain_hybrid.py ... \
    --use-distributed-optimizer \
    --engram-vocab-sizes 129280 129280 --engram-layer-ids 2 10 \
    --engram-variant qwen --engram-eos-token-id 151643 --engram-unigram-vocab-size 151936 \
    --engram-parallel-size 128
```

For a decoder integration, including a single-GPU forward and backward example and the
released Qwen checkpoint settings, see [Use the Qwen PLE module](qwen-ple.md).

## Variants

The CLI selects a preset. Python hosts can pass an `EngramVariant` directly as
`EngramConfig.variant`. For example, `EngramVariant("raw", "gated", build_multipliers=fn)`
combines raw IDs with per-channel gates. The function takes vocabulary size, order,
zero-based memory ordinal and seed, and returns one positive odd int64-safe multiplier
per order position. Omit it to load the remap and multipliers from a tokenizer artifact.
Choose EOS resets independently with `resets_windows_at_boundary_token`. Use a new name
for a custom combination. Existing checkpoint importers require the matching preset.

| | `deepseek` (default) | `deepseek_v41` | `qwen` |
|---|---|---|---|
| Token preprocessing | Offline tokenizer compression artifact (`--engram-tokenizer-map`) | As `deepseek` | Raw token IDs, no artifact |
| Hash multipliers | PCG64, stored in the artifact | As `deepseek` | splitmix64, computed in process |
| Table sizes | Next unused prime above each order's budget | As `deepseek` | Per-head n-th prime after the shared budget |
| n-gram boundary | Left padding with the compressed pad token (`--engram-pad-token-id`) | As `deepseek` | Windows reset at every EOS (`--engram-eos-token-id`) |
| Projections | Biased key and value projections | One bias-free projection for the keys and the value | Bias-free key and value projections |
| Gate | Group RMSNorm of key and hidden state | Per-channel gate weights, FP32 arithmetic | As `deepseek`, with zero-centered gamma |
| Short convolution | Yes | No | Yes |
| Positions of a packed row that hold no token | Gated like every position | Gate closed | Gated like every position |

The `deepseek_v41` variant computes the forward of the DeepSeek-V4.1 module and uses its
parameter names (`wkv`, `q_weight`, `k_weight`). It ignores `--engram-kernel-size`. With BF16
parameters it adds the memory to the hidden states in FP32 and rounds once. Its tables remain one
per hash head, whereas the DeepSeek-V4.1 module stores one fused table per layer.

The positions of a packed row that hold no token are those after the last document boundary
and, when the row says how many tokens each document holds, the padding of every document. For
contiguous and padded zigzag CP rows, `cu_seqlens_q` counts the tokens and
`cu_seqlens_q_padded` holds the positions. The `--sft` path counts the padding at the
end of a row as part of the last document, so its rows have no such position and their padding
is gated like every position.

The `qwen` variant also needs `--engram-unigram-vocab-size`, the Hugging Face `vocab_size` that
bounds the multipliers. The padded vocabulary must not exceed it, and every
`--engram-vocab-sizes` entry must be equal.

`tools/engram/generate_tokenizer_map.py` builds the artifact of the `deepseek` and
`deepseek_v41` variants. It is the only
component that loads a Hugging Face tokenizer. `tools/engram/convert_qwen_ple.py` converts
Hugging Face PLE weights into one PyTorch bundle per selected layer.
It reads whole tables or row shards, including Qwen3.8-Flash-Next's 128
`ngram_embedding.shard_N.weight` tensors, in numerical shard order. Only the tail rows
used for divisibility padding are dropped. Conversion holds the output for one layer in
host memory (about 95.4 GiB of BF16 table weights for Qwen3.8-Flash-Next) and reads
one source shard at a time. Pass the bundle path to `load_bundle_into_engram` before
building the optimizer. It checks the hash settings and reads this rank's rows via mmap.

## Configuration

Engram is enabled by `--engram-vocab-sizes`.

| Flag | Default | Meaning |
|---|---|---|
| `--engram-vocab-sizes` | – | Table budget for each n-gram order, from 2 through the maximum order |
| `--engram-layer-ids` | – | 1-based global layer IDs that get a memory |
| `--engram-max-ngram-order` | 3 | Largest n-gram order hashed |
| `--engram-num-hash-heads` | 8 | Hash heads (tables) per order |
| `--engram-memory-dim` | 512 | Memory width per order, split evenly over its heads |
| `--engram-kernel-size` | 4 | Kernel size of the causal short convolution, dilated by the maximum order; unused by `deepseek_v41` |
| `--engram-hash-seed` | 0 | Seed of the hash multipliers |
| `--engram-embedding-lr-multiplier` | 5.0 | Multiplier on the tables' maximum and minimum learning rates |
| `--engram-embedding-weight-decay` | 0.0 | Weight decay of the tables |
| `--engram-freeze-embedding` | off | Keep the tables fixed; the dense part still trains |
| `--engram-parallel-size` | – | Use the DP x CP layout with row groups of this many ranks |
| `--engram-max-parallel-size` | – | Use the DP x CP layout with row groups of at most this many ranks (see [Choosing the number of row shards](#choosing-the-number-of-row-shards)) |
| `--engram-communication-backend` | `nccl` | `symmetric` or `nccl` |
| `--engram-table-storage` | `model` | Table storage dtype, either `model` or `mxfp8` |
| `--engram-symmetric-workspace-mb` | 64 | Workspace of the symmetric transport, per rank |

Layer IDs follow `--hybrid-layer-pattern` with the pipeline separators (`|`) removed, so the
same IDs work for any pipeline split. A selected layer must be a transformer layer (attention,
MLA, MLP, MoE and similar); a Mamba layer cannot carry the memory. MTP layers never get one.
The memory is added to the residual stream before the layer runs. With the hybrid
hyper-connection wrapper (`--enable-mhc-connections`), it is added to every residual stream
before the wrapper's read gate.

The training adapter builds `EngramConfig` from CLI or YAML arguments and validates the
HybridModel, dataset and parallel settings before allocating the tables.

## Table layouts

Each table is split into contiguous, possibly uneven row ranges. With `R` rows over `N` owners,
owner `r` holds `R // N` rows, plus one for `r < R % N`. The full table is never allocated, and
no padding enters the logical shape.

### EP layout

The tables are expert parameters (`allreduce=False`). DDP reduces their gradients over
expert-data-parallel, and the distributed optimizer shards their state with the experts'. EP
works without MoE layers when Engram is enabled. When MoE and Engram coexist, they share the
EP group. Engram issues its own all-to-alls over the EP group, separately from the MoE token
dispatcher, so it works with any dispatcher. `--moe-expert-rank-capacity-factor` is rejected
(see the limitations).

### DP x CP layout

`--engram-parallel-size P` reads each pipeline stage's data-parallel times context-parallel
group (dp_cp) in rank order as a `[replica, shard]` mesh. Rows are sharded over `P` consecutive
ranks and replicated over the ranks at the same position in the other shards. `P` must divide
the size of dp_cp. With tensor and expert-tensor parallel sizes of 1, dp_cp contains every EP
group as a contiguous block, so:

- `P = size(dp_cp)` gives every row a single owner, which minimizes table memory;
- `P = size(EP)` reproduces the EP layout's row ranges, initialization and checkpoint shards.

The tables form their own parameter domain (`engram`), with their own DDP buffers and their own
distributed optimizer over the replica group. When the replica group has one rank, it is never
reduced, and no communicator is created for it.

Requirements:

- `--use-distributed-optimizer` and `--num-distributed-optimizer-instances 1`. Muon can use
  either the padded or compact layer-wise layout;
- tensor-parallel and expert-tensor-parallel sizes of 1, and no GTP;
- a distributed checkpoint format;
- no Megatron-FSDP or FSDP2, no `--overlap-param-gather-with-optimizer-step`, and no
  `--distrib-optim-fully-reshardable-mem-efficient` together with
  `--dist-ckpt-optim-fully-reshardable`;
- no `--tensor-metrics`;
- with `--fake-process-group`, a single pipeline stage.

#### Choosing the number of row shards

`P` is the number of row shards of every table, and every shard has `size(dp_cp) / P` replicas.
With `T` table parameters in a pipeline stage, each rank of the stage holds about:

- `T / P` parameters, and as many gradients in the gradient buffer (FP32 by default, so twice
  the bytes of BF16 parameters);
- the optimizer state of `T / size(dp_cp)` parameters, whatever `P` is: the tables' distributed
  optimizer splits the state of a shard evenly over its replicas.

Doubling `P` to `2P` therefore frees the parameters and gradients of `T / (2P)` table
parameters on each rank, half of what the doubling before it freed.

A shard with more than one replica (`P < size(dp_cp)`) is kept in sync densely. In every
training step, DDP reduce-scatters the whole gradient buffer of a rank's shards over the
replica group, and the parameter all-gather after the optimizer step fills the whole parameter
buffer over it, whichever rows the step looked up. With one owner per row
(`P = size(dp_cp)`), both are skipped. Frozen tables (`--engram-freeze-embedding`) have no
gradient buffer and no optimizer state, and neither collective runs for them.

A smaller `P` does not shrink the lookup: the rows a rank looks up, and the gradient rows it
returns in backward, are set by the token positions it holds, whatever `P` is. `P` sets where
they go: to the owners of the rows among the `P` ranks of the row group, the rank itself
included. A smaller `P` thus gives each rank fewer peers, and keeps the lookup inside a node or
an NVLink domain when the row group fits in one. With `P = 1`, each rank holds whole tables and
looks rows up locally.

A row group is `P` consecutive ranks of dp_cp, in increasing global rank. In the default rank
order, the ranks of a pipeline stage are consecutive, so each row group is a run of `P`
consecutive global ranks that starts at a multiple of `P`. If the launcher places the global
ranks in order, `G` on each node or in each NVLink domain, every row group stays inside one
node or domain when `P` divides `G`. With `--use-tp-pp-dp-mapping` and several pipeline stages,
the ranks of a stage are interleaved with those of the other stages, and this rule does not
apply.

`--engram-max-parallel-size C` is given instead of `--engram-parallel-size` (passing both is
rejected) and sets `P = min(size(dp_cp), C)` at startup; a dp_cp size above `C` must be a
multiple of `C`. One set of arguments then serves every such job size. Up to `C` ranks in
dp_cp, each row has one owner; from `C` ranks on, the tables keep `C` row shards and only gain
replicas. Moving a run between two job sizes changes `P`, and so reshards the tables, unless
both have at least `C` ranks in dp_cp; see [Checkpointing](#checkpointing) for what loads
across a change of `--engram-parallel-size`.

## Lookup backends

NCCL is the default for both layouts. The EP layout supports only NCCL.

### `nccl`

The owner of each row is computed in closed form. Requests are exchanged with
`all_to_all_single`, the owners gather their rows, and the rows return through a differentiable
all-to-all. Backward sends gradients back to the owners, which accumulate them. In
deterministic mode, the owner sums repeated rows with a segmented reduction instead of atomics.

### `symmetric`

The symmetric transport is a CuTe DSL and NCCL4Py device transport from
[NVIDIA/Megatron-LM#7224](https://github.com/NVIDIA/Megatron-LM/pull/7224). Each row group gets
one NCCL4Py communicator, which serves only the device API. It is created with one CTA and
NVLS disabled, as no NCCL kernel ever runs on it. One lookup:

1. finds the unique rows and their owners;
2. exchanges one row of counts and registration flags per peer;
3. reads the rows: owners in the same NVLink (LSA) team are read directly from their registered
   table windows, and owners elsewhere receive the requests and send the rows back through GIN.

Backward sums the gradients of duplicate rows in FP32, sends them to their owners in one
exchange, and adds them row-sparse into DDP's `main_grad`. No dense table gradient is built.

Requirements:

- CUDA, Triton, `nvidia-cutlass-dsl >= 4.8.1`, and `nccl4py >= 0.6.0` with the same NCCL version
  as the runtime library and the device bitcode (`libnccl_device.bc`) linked into the kernels;
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, so the tables can be registered as NCCL
  windows. With Transformer Engine CUDA graphs, Megatron then also requires
  `NCCL_GRAPH_REGISTER=0`;
- multi-node NVLink for LSA teams that span nodes (`NCCL_MNNVL_ENABLE=1`, IMEX channels), and a
  GIN-capable network plugin for row groups that span NVLink domains;
- no `--fake-process-group`, `--moe-use-upcycling` or `--inprocess-restart`.

The transport's barrier and exchange kernels spin-wait on their peers and cannot time out.
Every rank of a row group issues the same calls in the same order, including ranks with no
rows. A rank that fails aborts its transports and exits, and the launcher (torchrun, or
`srun --kill-on-bad-exit`) then stops the peers. A silent peer death needs a hang detector, such
as the NVIDIA Resiliency Extension's, or the job's time limit.

## Memory

The table, gradient and optimizer bytes scale with the rows each rank owns. In the DP x CP
layout with `P = size(dp_cp)`, the parameter and gradient buffers are half of what EP 64 x
expert-DP 2 holds. The optimizer state is the same in both layouts. With 300B table parameters
on 128 GPUs, `P = 128` takes 13.1 GiB less per GPU: 4.4 GiB of bf16 parameters and 8.7 GiB of
FP32 gradients.

The lookup backends differ in the device memory that NCCL holds outside PyTorch's allocator,
per GPU, measured on GB300 after two training steps:

| Row group | `symmetric` | `nccl` |
|---|---|---|
| `P = 4`, one node | About 125 MiB | About 1.1 GiB |
| `P = 8`, two NVLink domains | About 205 MiB | About 650 MiB |
| `P = 128`, two NVLink domains | About 560 MiB | About 2.1 GiB |

The `symmetric` cost is all allocated at start-up: the 64 MiB workspace
(`--engram-symmetric-workspace-mb`), a communicator of 16 to 20 MiB, and the device-API
resources, including the GIN contexts across NVLink domains. `NCCL_MAX_CTAS` in the environment
overrides the communicator's one-CTA configuration and brings back about 6 MiB per extra
channel. The `nccl` cost is mostly peer-to-peer buffers that the first all-to-alls set up. It
depends on the number of NVLink peers and on the number of channels NCCL gives each peer, which
is smaller in larger groups. Peers in another NVLink domain use shared network pools instead.

## Known issue: cross-node all-to-all with the SPCX network plugin

The `nccl` backend sends all-to-alls with uneven splits across nodes. The SPCX network plugin
(`NCCL_NET_PLUGIN=spcx`) can drop part of such grouped sends. The receiver then reads stale data
or hangs. This is reported for SPCX 1.4, as shipped in NGC PyTorch 26.07-era images. No fix has
been confirmed for later versions. See
[NVIDIA-NeMo/Megatron-Bridge#5462](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/5462)
and the Megatron Core 0.19 known issues. Engram is affected when the EP layout or the `nccl`
backend spans NVLink domains. NCCL logs `Using network SPCX` when the plugin is active.

Each of these workarounds avoids it:

- `NCCL_NET_SHARED_COMMS=0`;
- `NCCL_PXN_DISABLE=1`;
- `NCCL_NET_PLUGIN=none NCCL_NET=IB`.

Under Slurm with Pyxis, variables that the image or enroot already sets keep their image values
unless they are passed with `srun --container-env=NAME,...`. Check the NCCL INFO lines
(`... set by environment to ...`) to confirm that a workaround applied. The `symmetric` backend
issues no all-to-all.

## Optimizer

Only the table weights carry `is_engram_embedding=True`. A parameter override multiplies their
maximum and minimum learning rate by `--engram-embedding-lr-multiplier` and sets their weight
decay. The projections, gates, norms and convolution follow the model's ordinary settings. With
Muon, the tables are embedding parameters and go to Adam.

`--engram-freeze-embedding` keeps the tables fixed. They still serve lookups but take no
gradient, so they get no gradient buffer and no optimizer state.

## Checkpointing

Each table is saved as an irregular `ShardedTensor` whose global shape is the full table and
whose local shard is the owned row range. Replicas are marked as such. The model weights
therefore load under a different EP size or `--engram-parallel-size`, and across the EP and
DP x CP layouts.

The tables' optimizer state follows the checkpoint format:

- In the default format, it loads at another data- or context-parallel size with the same layout
  and the same EP size or `--engram-parallel-size`.
- To change the layout, the EP size or `--engram-parallel-size`, save it fully reshardable
  (`--dist-ckpt-optim-fully-reshardable`). It then loads when the table optimizer sits at the same
  position in the chained optimizer of both runs. Otherwise, resume with `--no-load-optim`.

## Pipelines, recomputation and CUDA graphs

- Pipeline and virtual pipeline parallelism: before each schedule, the first stage prefetches
  the microbatch token IDs and broadcasts them to every stage. Every model chunk then reads its
  memory's tokens without a forward-time collective.
- Sequence parallelism: hashing runs on the full sequence before the sequence-parallel split,
  and the short convolution, in the variants that have it, fetches its left context from the
  previous tensor-parallel rank.
- Context parallelism uses the residual layout (`--global-cp-layout`, zigzag or contiguous).
  Engram runs before attention or a mixer converts its compute branch. It restores the token
  row from the shards of the context-parallel ranks, hashes it, and keeps the rows of its own
  positions. The short convolution takes its left context from the neighboring ranks, so the
  rows of a memory layer must be long enough to hold that context: in one zigzag chunk of an
  unpacked row for a zigzag layer, and in one contiguous slice for a contiguous layer.
- Packed sequences (THD) on the `--sft` path reset n-gram windows at document boundaries. The paper and Qwen
  variants convolve across these boundaries. Under context parallelism a
  packed row is split per document in the zigzag layout and like an unpacked row in the
  contiguous one, where documents straddle ranks. The memory and the residual share the
  boundary token IDs and document boundaries even when `--attention-cp-layout` and
  `--linear-attention-cp-layout` differ. With pipeline parallelism packed rows require
  `--pad-packed-seq-alignment max` and `--max-seqlen-per-dp-cp-rank` equal to the packed row
  width (`--max-seq-length-per-sample` when it is set, `--seq-length` otherwise).
  `--dataloader-inter-document-masking` with context parallelism requires `--sft`.
- Activation recomputation replays the memory from the token IDs, on every rank of a row group
  together. A model that calls the module itself can replay the fusion alone, see
  [Lookup ahead of the fusion](#lookup-ahead-of-the-fusion).
- Transformer Engine per-layer graphs can capture MoE scopes (`--cuda-graph-modules moe`,
  `moe_router` or `moe_preprocess`) when Engram sits on a non-MoE layer. The lookup runs eagerly.

### Full-iteration CUDA graphs

Add the following options to a `pretrain_hybrid.py` Engram run to capture the forward and
backward passes, including the lookup. Use fixed-size, unpacked microbatches.
The table row group may span multiple data-parallel ranks with either the NCCL or symmetric
backend. At least one warmup step initializes the lookup before capture.

```sh
--cuda-graph-impl full_iteration --cuda-graph-warmup-steps 2 \
--no-check-for-nan-in-loss-and-grad
```

The training loop copies fresh token IDs into static buffers before each replay. Each rank
warms up with its own capture shape. Shapes may differ across ranks and must stay fixed on
each rank. Use the same microbatch shape for training and evaluation. The token values,
row owners and numbers of unique rows may change on every replay.
The optimizer updates the table storage in place after replay with the usual training settings.
Moving table storage requires reinitializing the transport and recapturing the graph.

For a given requester and owner, the maximum requests for one table is the smaller of
the requester's token count for that table and the number of table rows on that owner.
The NCCL all-to-all uses the sum of these bounds across tables as its capacity for the pair
and transfers padding to fill the unused slots. The symmetric transport also reserves GPU
buffer space ahead of capture and transfers only the valid deduplicated rows for each pair.

## Lookup ahead of the fusion

HybridModel normally looks up rows at each memory layer. In eager CUDA training,
`--engram-overlap-lookup` (or `EngramConfig(overlap_lookup=True, ...)`) submits lookups
on a side stream. The first stage can issue requests before token embedding. Each
consumer waits for its own rows. Evaluation keeps the inline path. Full activation
checkpointing retains the retrieved rows and passes them into the checkpoint, so replay
repeats fusion without fetching rows again. This can increase activation memory.

For dense TP1/CP1/PP1 stacks without custom layers or pending parameter publication,
one worker submits the stage’s lookups in order. With multiple Engram layers on the
stage, the worker submits all local lookups as a batch before the host starts launching
model compute. Each layer waits on its own CUDA event at fusion. A single lookup
can still be submitted concurrently with compute.
Other layouts submit one ahead on the caller thread. Overlap depends on the
work available before fusion. CUDA graph capture and symmetric MXFP8 are unsupported
with this option. Backward follows the original autograd edges.

Custom hosts can schedule a lookup on the caller's stream:

```python
result = engram.lookup(input_ids, packed_seq_params)
...
hidden_states = engram(hidden_states, add_to_hidden_states=True, lookup=result)
```

For a CUDA side stream, call `pending = prefetch_lookup(engram, input_ids, packed_seq_params)`
from `megatron.core.models.engram`, then pass `lookup=pending.wait()` at fusion. The wait
orders the consumer stream after the producer. Dynamic counts can still block the caller.

`lookup` returns an `EngramLookupResult`, which holds all the fusion needs from the row: the
rows of this rank's positions (`memory`, `[S, B, memory width]`, which carries the gradient edge
to the tables), the positions that hold a token (`valid`, see [Variants](#variants)) and the
positions of the documents of a packed row (`cu_seqlens`). The two calls compute what the
single call computes, bit for bit. `input_ids` and `packed_seq_params` are those of the layer,
in its context-parallel layout.

- The lookup is a collective over the ranks that share the tables, and so is the return of its
  gradient. Make every result with gradients enabled when the tables train, and consume it in
  exactly one call, the same one on every rank, with the calls in the same order on every rank.
- To recompute a region that holds the fusion, pass `result.memory` to the region as one of its
  tensor arguments and rebuild the result inside it, as
  `EngramLookupResult(memory, result.valid, result.cu_seqlens)`. The region then replays the
  fusion only, and returns the gradient of the rows to the one lookup made outside it.
- Eager lookups have data-dependent shapes. Keep prefetch outside graph capture.

## Limitations

Rejected at startup, unless noted:

- GPT models (Engram is integrated into hybrid models only; `GPTModel` rejects it) and
  `hybrid_layer_config_list`;
- inference and generation (`--transformer-impl inference_optimized` is rejected at startup;
  any other inference or generation call raises in the model's forward);
- FP16 parameters and FP4 training (BF16 and FP32 parameters work, and FP8 or MXFP8 recipes run
  the rest of the model);
- Megatron-FSDP and FSDP2;
- ModelOpt model building, including ModelOpt distillation (rejected when the hybrid model is
  built). Offline logits distillation (`--logits-save-dir`, `--logits-load-dir`) is not
  rejected and has not been validated with Engram;
- whole-layer CUDA graphs, and full-iteration CUDA graphs with MXFP8 table storage;
- sequence-packing schedulers (including the one `--use-varlen-dataset` selects) and dynamic
  context parallelism;
- `--overlap-moe-expert-parallel-comm`, `--moe-shortcut-connection`,
  `--moe-expert-rank-capacity-factor`, wide residuals and muP;
- hash-routed MoE layers together with sequence parallelism.

Engram tables use the model parameter dtype by default. Set
`--engram-table-storage mxfp8 --fp8-format e4m3 --fp8-recipe mxfp8 --fp8-param-gather`
with BF16 training to store table weights as E4M3 with one E8M0 scale per block of 32 values.
The width per hash head must be a multiple of 32.
The NCCL and symmetric backends fetch the requested quantized rows and their scales.
The lookup returns embeddings in the model parameter dtype for the variant's projection and
gate. Layers selected by `--first-last-layers-bf16` keep their original table dtype.
MXFP8 tables currently use eager lookup. CUDA Graph lookup requires model-dtype tables.

Cross-microbatch request deduplication and prefetching remain unsupported.

## Credits

The package comes from the Engram support in
[NVIDIA/Megatron-LM#7231](https://github.com/NVIDIA/Megatron-LM/pull/7231) and
[NVIDIA/Megatron-LM#7553](https://github.com/NVIDIA/Megatron-LM/pull/7553) by Li Tao. The
parameter replica domains and the symmetric transport come from
[NVIDIA/Megatron-LM#7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) by Hongxiao Bai.
The fusion of the `deepseek_v41` variant follows the DeepSeek-V4.1 Engram module of the same
pull request, by Deyu Fu and Hongxiao Bai.
