# V4.1 text training draft

This composition uses main's HybridModel, MoE, distributed optimizer and packed CP
path. Each logical block is `VE`: CSA2 attention followed by MoE. It does not
include vision, DSpark or FP4 QAT. The fused attention uses
main's 512-dimensional KV path, with BF16 or MXFP8 index selection, H32/H64 and D128. MXFP8 selection
requires SM100 or later and the cuDNN backend; indexer supervision retains its
original BF16/FP32 path.

A small GPU smoke configuration (requires the normal Megatron CI container,
FlashMLA and cuDNN Frontend):

```bash
uv run python -m torch.distributed.run \
  --nproc-per-node=1 pretrain_hybrid.py \
  --dsv4-version v4.1 --hybrid-layer-pattern VEVEVE \
  --num-layers 6 --hidden-size 256 --num-attention-heads 64 \
  --multi-latent-attention --q-lora-rank 128 --v-head-dim 512 \
  --qk-pos-emb-head-dim 64 --output-projection-groups 8 \
  --output-projection-lora-rank 32 --qk-layernorm --normalization RMSNorm \
  --csa-compress-ratios '[2,0,2,0,2,0]' --csa-window-size 128 \
  --csa2-kv-source-layers 0 --csa2-index-source-layers 0 2 \
  --dsa-indexer-n-heads 64 --dsa-indexer-head-dim 128 --dsa-indexer-topk 128 \
  --no-dsa-indexer-rotate-activation --dsa-kernel-backend cudnn \
  --dsa-indexer-loss-coeff 0.01 --enable-mhc-connections --mhc-single-pass \
  --num-experts 8 --moe-router-topk 2 --moe-ffn-hidden-size 256 \
  --moe-token-dispatcher-type alltoall --swiglu --disable-bias-linear \
  --attention-dropout 0 --hidden-dropout 0 --bf16 \
  --seq-length 1024 --max-position-embeddings 1024 \
  --micro-batch-size 1 --global-batch-size 8 --train-iters 10 --lr 0.0001 \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 256 \
  --eval-interval 1000 --eval-iters 1 --num-workers 0 \
  --no-create-attention-mask-in-dataloader --untie-embeddings-and-output-weights
```

Source IDs and compression ratios above use **physical** V/E layer positions.
`DeepSeekV41Config.from_hf()` converts the released logical block IDs to that
representation. For the 40-block schedule, Full source IDs are `[4,16,28,40]`,
index sources are `[4,16,28,40,48,56,64,72]`, and candidate source is `40`.
The first two logical blocks use window-only attention, the next 18 use r2,
and the final 20 use r1. Insert zero ratios at all E positions.

Engram is enabled with `--engram-config options.json --engram-token-map map.pt`.
The JSON contains the `EngramConfig` fields. Layer IDs here are **logical block
IDs**. `map.pt` must contain the int64 tensor produced from the exact released
tokenizer by `build_compressed_token_map`; an identity map is not a substitute.
The table counts must match the released distinct-prime layout.

The same JSON controls row parallelism and the optional lookup runtime. For a
128-rank physical stage (TP1), the following fields shard Engram over all 128
ranks independently of MoE EP64:

```json
{
  "parallel_size": 128,
  "prefetch": true,
  "defer_grad_transfer": true,
  "buffer_budget_mb": 1024,
  "communication_backend": "hybridep",
  "hybridep_chunk_size": 32768
}
```

Merge these fields into the existing architecture JSON. `parallel_size` must
divide the physical stage's DP×CP size; the remaining factor is the number of
table replicas. The builder creates the groups once, and the parameter domain
carries them through DDP, optimizer ownership, Sinkhorn statistics and checkpoint
replica metadata. Independent row parallelism currently requires TP1, no GTP
remapping, standard Megatron DDP and one distributed optimizer instance. Use
LayerWise for Muon/Sinkhorn, or DistributedOptimizer for Adam/SGD. When changing
from the legacy expert optimizer domain to the new `engram` domain, load model
weights with a fresh optimizer; automatic migration of legacy optimizer groups
is not implemented.

Omitting `parallel_size` preserves the existing EP/expert-DP partition and
optimizer domain. `prefetch` and `defer_grad_transfer` default to false and can
be enabled independently. The original lookup remains available when both are
off with the NCCL or HybridEP backend; the static backend below requires both
off. Prefetch stages token/THD metadata before
the PP schedule, shares it across VPP chunks, deduplicates each batch's requests,
and batches route counts and symmetric window validation for each local chunk's
schedule. CUDA/Triton request preparation uses fixed-capacity sorting and compaction:
unique lengths stay on the GPU until the existing batched count readback. Tickets
then keep exact-sized request buffers, rather than padded backing allocations.
The native fallback retains its dynamic deduplication. Prepared tickets retain
the published table storage for that training step; payloads are still fetched by
the bounded one-microbatch lookahead. Each
new schedule checks for storage replacement on every shard after completing
parameter publication. With the symmetric backend, preparation also exchanges
request IDs in bounded batches and caches owner-side IDs and sorting indices.
Forward and backward reuse these routes, so the first backward sends only gradients.
Completed delivery releases each ticket's owner cache after its last queued or in-flight
gradient, restoring budget for later prefetches and merged transfers. A subsequent backward through a
retained graph uses the original requester IDs and sends ID-plus-gradient packets.
Standalone lookup keeps its per-call validation.
Tickets are carried to the matching consumer. Lookup runs outside full
recomputation and partial CUDA graphs; projection and gating retain their normal
recompute behavior. Deferred backward coalesces queued microbatches per table,
delivers row gradients to their owners, then lets DDP reduce replicas.
CUDA reservations can submit these writes early when the current allocation fits
but another equal allocation would exhaust the buffer budget. Submission does not
join the caller to the transport stream. Deferred CUDA gradients use one resident
byte arena shared by the local tables. FIFO retirement returns ranges to that arena;
the next producer waits on their completion events on its GPU stream before reusing
the same storage. The arena remains charged even when all ranges are free. Final
gradient publication makes the DDP caller stream wait for owner writes without
blocking the CPU. The arena survives schedule resets; growth for a larger schedule
and resource destruction can still synchronize before releasing old storage.
Initialize or zero table gradients before reservations can submit pending writes.
Lookup and gradient delivery continue to share one transport stream; this permits
overlap with independent model computation, not simultaneous lookup and gradient
transport. Scheduling does not depend on rank-local event polling.

Full-iteration CUDA graphs support the static backend below and the prepared
symmetric schedule described later in this section.

`communication_backend: "static"` keeps the exact lookup but plans nothing on the
host, so `--cuda-graph-impl full_iteration` can capture it. Each hash column of a
layer addresses its own prime bucket range of the fused table, so its requests
can only reach the shards whose rows overlap that range. Every (requester, shard)
pair gets a fixed block of (columns that shard serves) x (tokens) slots, which
holds any data; unused slots carry row ID -1. All exchange sizes follow from the
table layout and the token count. Row IDs travel as int64, rows (MXFP8 bytes and
scales, or BF16 values) return in the same static layout, and backward sends the
BF16 row gradients back the same way. Each shard sums a row's gradients
sequentially in FP32, in (source rank, request) order, rounds once to the
parameter dtype and, with gradient accumulation fusion (the training default)
and Megatron DDP, adds the result straight into `main_grad`, so no table-sized
gradient is built. Results are bit-identical to the NCCL backend for MXFP8 tables
and for BF16 tables with `--deterministic-mode`; other BF16 runs change from
`F.embedding`'s backward order to one sequential FP32 sum per row. With a single
shard the same gather and backward run without an exchange.

The static backend requires the same number of tokens per call on every rank of
the Engram shard group (fixed-length packing; per-rank variable token counts need
the NCCL or HybridEP backend). Eager calls check this on the device with one small
all-reduce and an asynchronous assert, so a mismatch aborts the CUDA context
instead of hanging; captured graphs skip the check. A hash ID outside its
column's bucket range trips a device assert as well. It supports one table per
module and neither `prefetch` nor `defer_grad_transfer`; capture needs CUDA and
Triton (CPU tensors use a reference path). With full-iteration graphs, Engram also
requires `--cuda-graph-warmup-steps` of at least 1. The exchange carries about
(shards + columns - 1) / columns times the requested rows: 1.29x for 8 shards and
24 columns, 3.6x for 64 shards. Keep the shard group (EP, or `parallel_size`)
within one NVLink domain.

`buffer_budget_mb` bounds cached owner routes and reserved row-payload/gradient capacity,
shared across local tables and VPP chunks. For the symmetric backend it also includes
`communication_workspace_mb` (default 256 MiB) per distinct shared transport.
Configure the two independently: increasing the total budget does not resize the
communication workspace. For example, `buffer_budget_mb: 1536` with
`communication_workspace_mb: 256` adds 512 MiB for runtime buffers while keeping
transport geometry unchanged. The workspace is charged once for tables sharing
the same transport and must leave room in the total budget for runtime buffers.
NCCL and HybridEP do not use this symmetric workspace setting.
Pressure flushes pending gradients
and evicts optional prefetch payloads, which can be fetched again. If necessary,
owner-route caches are reclaimed and delivery falls back to ID-plus-gradient
packets. The budget does not bound model activations, saved requester routes,
transient tensor operations,
DDP/optimizer storage or opaque NCCL/HybridEP allocations. A single lookup that
cannot fit raises an error requesting a larger budget; rows are never dropped.
Payloads and the persistent CUDA gradient arena are charged separately while resident;
CPU and nondeferred paths retain per-gradient reservations.
Prefetch skips optional loading when the remaining space cannot hold its payload
and transfer scratch. Delivering pooled gradients does not release the resident
arena's budget. CPU/nonpooled gradients can still be delivered early to make room.
Already prefetched payloads are kept; a skipped load waits until consumption.
Lookup/transfer scratch is shared rather than reserved for every live ticket;
gradient admission leaves enough room for delivery, and coalesced exchanges are
split when their concatenation and packet buffers would exceed the budget.
Symmetric gradient delivery releases outgoing packets before decoding and reads
received gradients through packet-backed views. Its scratch reservation covers
the larger of the exchange and receive-regrouping peaks, including request IDs
and row-order tensors.
Cached routes use sorted indices to accumulate from the received gradient buffer,
without copying it into table order. Eligible cached FP32 batches send directly
from the original gradient tensors through small segment descriptors, avoiding
a concatenated outgoing gradient buffer. Their reservation covers received rows,
IDs and stable sorting scratch; fallback paths retain their larger bounds.
Fallback coalesced symmetric gradients are written directly into the final
outgoing packet.
All decisions use group-wide row bounds, including empty or skewed shards.

The experimental `communication_backend: "symmetric"` binds NCCL4Py + CuTe DSL.
Within an NCCL LSA domain it reads registered table rows directly. Cross-domain
requests, packed FP8 bytes/scales and gradients use GIN. Two receive slots per
sender bound staging memory; GPU completion signals protect slot reuse, without
per-chunk host launches or collectives. The existing Triton activation repack is
reused; sorted duplicate gradients are accumulated by one Triton writer per row.
Standalone count planning uses a collective per lookup; prepared schedules batch
the counts and registration change flags. Full object metadata is exchanged only
when any rank's storage signature changes. Registration is reused while storage
is unchanged and collectively refreshed after an optimizer/DDP allocation change.
Prepared schedules exchange storage-change flags alongside route counts, using
the same collective and host readback. A batched GPU kernel builds forward and
reverse split descriptors, retained with their CuTe views until schedule reset.
Standalone and merged routes upload descriptors asynchronously and reuse them
for the route lifetime. Descriptor storage is included in the runtime budget.
Lookup derives peers from split intervals without materializing a peer vector.
Aligned 1024-byte rows use 128-bit vector copies with 32 words per thread;
other row widths and unaligned views retain the scalar copy path.

The low-level `EngramDeviceTransport.prepare_exchange` interface separates
transport preparation from launch for CUDA Graph validation. Prepare and warm up
outside capture with fixed source/output buffers and CUDA `[shards, 4]` split
descriptors; the returned callable transfers only the effective GPU-counted rows.
Descriptor values may change on replay, but addresses and capacities must stay
fixed, with matching peer counts and in-bounds, disjoint receive intervals.
Retain the callable and transport until all dependent graphs are destroyed and
serialize every use of a shared transport. Its GPU sequence counters persist
across replay. Model capture uses the prepared lookup/runtime below, rather than
the eager runtime's host routing and dynamic buffer lifecycle.

For single-table lookup validation, `embedding.prepare_symmetric_lookup(hash_ids,
workspace_bytes=..., output_width=..., needs_wgrad=..., backward_rounds=1,
owner_workspace=None)` binds a fixed-shape lookup
and returns a callable. Prepare after materializing table storage and binding a
contiguous FP32 `main_grad`, then warm up the complete forward/backward before
capture. Both warmup and capture update gradients. BF16 returns embedding rows;
MXFP8 requires `output_width` and returns the packed activation. `needs_wgrad`
controls the activation's columnwise representation, not table gradients.
Routing uses GPU deduplication, count exchange and prefixes; the payload and
gradient exchanges send only valid rows. Owner reduction retains the eager
symmetric FP32 reduction order. Table values and input IDs may change in place
between replays; storage, shapes and `main_grad` must remain fixed.

Each prepared lookup owns one forward/backward slot. `backward_rounds` must be
the same positive integer on every shard (one shard always uses a local copy).
GPU quantiles choose complete-row partitions, then GPU binary searches form the
per-peer intervals. All rounds launch, including empty ones. A row's contributions
stay in the same source order and are reduced once, preserving the FP32 sum.
At maximum owner capacity U, P shards and R rounds, receive capacity is bounded
by `min(U, ceil(U/R) + P - 1)`. For U=1,048,576, P=128 and D256, four rounds
reduce the FP32 receive buffer from 1 GiB to about 256.124 MiB.

The short-lived owner requests/payload, sorting keys and receive gradients share
one byte arena. Pass `owner_workspace=other_plan.owner_workspace` to share it
between slots when large enough; serialize all arena users with stream/event
dependencies. Each slot retains independent rows, order, mapping, local payload
and requester gradients, so another slot's fetch does not overwrite its backward
state. `buffer_bytes` counts the arena once per plan; deduplicate a shared arena
when totaling multiple plans. It excludes operator scratch/model activations and
does not enforce the eager runtime budget. For the layout above with MXFP8, the
owner arena needs 280 MiB, including the simultaneous IDs and forward payload;
this is not the total lookup or training memory.

The prepared phases are `fetch`, `consume`, `produce_grad` and `deliver_grad`;
the callable still executes synchronously and its autograd backward delivers
immediately.

For fixed-schedule validation, a deferred `EngramRuntime` also exposes
`prepare_graph(lookups, backward_rounds=4, schedule=None)`, with ordered entries
`(module, hash_ids, output_width, needs_wgrad)`. Attach all tables before DDP
construction, then prepare after DDP has bound `main_grad`. The runtime reserves
two slots per table for one-microbatch lookahead, one requester gradient buffer
per table and one owner arena sized for the largest table. Inputs and schedule
remain fixed; input values and table values may change in place.
Named schedules can retain separate input tensors for different training and
validation microbatch counts while sharing the same table slots and workspaces.
They must use identical per-table shapes and formats. Select a prepared schedule
outside capture with `select_graph_schedule(schedule)` before running its graph;
graphs sharing a runtime execute serially. The budget counts the union of input
storage retained by every schedule, including validation inputs.

Inside the schedule, call `begin_graph_step()` after gradient initialization and
parameter staging. It publishes table parameters before forking the communication
stream. Use the existing `prefetch_ticket` and `consume` methods; consume can also
fetch on demand. Backward forms the local gradient, queues owner delivery on the
communication stream and returns without waiting for that delivery. Events guard
shared gradient-source reuse and payload consumption. Submit a slot's previous
backward before fetching its next microbatch. Finish through
`finish_deferred_gradients()` before gradient reduction; `finish_table_reads()`
also joins the schedule, including forward-only execution. No dynamic batch,
eviction or event-polling decisions occur in this path.

`graph_buffer_bytes` counts unique persistent buffer allocations, including retained
hash input storage and transport workspace, against `buffer_budget_mb`; it excludes
captured operator scratch, model activations and opaque backend allocations.
`reset()` retains buffers and validates storage bindings before replay. Graphs must
be destroyed before replacing bound storage or closing the runtime. The deferred
autograd path returns no parameter gradient: DDP readiness comes from the existing
producer finalizer, after all owner writes are joined.

`pretrain_hybrid.py` binds this schedule for symmetric Engram when
`--cuda-graph-impl full_iteration` is selected. It requires PP1/TP1 without VPP,
`defer_grad_transfer: true`, and at least one graph warmup step. Both prefetch
settings are supported. Batch preprocessing runs outside capture; tokens and
packed tensor metadata are copied into fixed storage, and hashes are refreshed
inside the graph. Each training/validation schedule requires fixed input shapes,
packed host metadata (including sequence count and maximum length), and a single
contiguous CP layout. Tensor values, including packed boundaries, may change.
Dynamic CP and layout plans are rejected before capture/replay. Changing tensor
shapes or host metadata requires rebuilding the graph and runtime. DDP parameter
publication and deferred-gradient finalization remain part of the captured
schedule; the optimizer runs outside it. Target-scale memory and performance
still require validation; the persistent-buffer budget excludes graph scratch
and model activations.

FP8 parameter gathers that reuse gradient storage require LayerWise optimizer
ownership, which stages its masters inside each captured gather. Standard
DistributedOptimizer's external staging is not supported by this schedule.
`overlap_param_gather_with_optimizer_step` is also rejected: its external work
handles cannot be finalized by replaying the captured GPU operations.

This requires `nccl4py >= 0.6.0`, CuTe DSL, and matching NCCL headers/runtime/device
bitcode. Prefer CuTe DSL 4.8.1: its
[release notes](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md#481-2026-10-15)
confirm the fix for zero-argument `cute.extern` calls across compilations.
Unmodified 4.8.0 can fail repeated NCCL barrier compilation with an MLIR context
mismatch. The isolated extern recompilation check passes with unmodified 4.8.1.
Four-GPU B300 smoke tests have passed with CuTe DSL 4.7.0,
NCCL4Py 0.6.0 and NCCL 2.32.3.
If setting `NCCL_HOME`, it must identify that same NCCL installation with
`lib/libnccl_device.bc`.
Cross-domain operation requires full-peer GIN connectivity; LSA-only groups do
not require GIN. Table windows are registered on an LSA subcommunicator; only
the bounded communication workspace needs global GIN registration. This avoids
imposing network-specific memory-registration requirements on entire tables.
Table allocations must be registerable CUDA VMM memory, e.g.
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; tables are never shadow-copied.
PyTorch storage starts need not be 4-KiB aligned. Window registration queries the
underlying CUDA mapping, registers from its base, and records each table's full
offset from that window so LSA reads handle different suballocations on peers.
The borrowed window buffer retains the original storage;
allocation queries and registration are cached until storage changes.

With prefetch and standard DDP, `pretrain_hybrid.py` publishes tables once per
forward/backward schedule and releases all readers before parameter updates,
including after forward-only execution. This covers noninterleaved PP; VPP and
FSDP retain per-lookup fences because they can republish parameters mid-schedule.
Gradient buffer-pressure flushes do not release table readers. Standalone calls
retain per-lookup fences by default; library callers opting into
`EngramRuntime.prepare(..., hold_table_reads=True)` must call
`finish_table_reads()` after all readers and before any parameter mutation.
No new training argument is required.

Prepared payloads in a held table-read scope reuse the preparation stream
dependency instead of joining the caller before every lookup. Deferred gradients
reuse event dependencies already established on each consumer stream, and arena
pressure reclaims already-submitted ranges before flushing pending gradients.
DDP publishes `main_grad` initialization after buffer zeroing or restoration and
invalidates it before offload; these per-parameter publications survive route
resets and shared-runtime VPP staging. Standalone callers without an initialization
publication retain the caller-stream wait, including late target zeroing.
Arena reuse waits only for readers of the allocated bytes; adjacent free ranges
remain allocatable together even when their completion events differ. Repeated
finish/reset calls reuse the caller's join until the runtime queues more work.
The runtime stream is owned by `EngramRuntime`; external work must not be queued
directly on it. Steady preparation reuses its publication dependency when the
gradient arena is unchanged; first allocation and resizing retain their joins.

Workspace is included in `buffer_budget_mb`; NCCL's internal allocations are not.
Transfers split each peer's rows into independent stripes, using separate credits
and slots within the same workspace budget. CPU proxy GIN uses up to 32 CTAs,
prioritizing concurrent peers over stripes per peer: 32 or more shards use 32
peer channels with one stripe, while smaller groups use up to eight stripes.
LSA-only groups and other GIN types use up to four peer channels and 32 stripes.
Small budgets use fewer stripes without growing the workspace.
Barrier and exchange executables are cached explicitly so steady
state calls avoid CuTe auto-JIT argument processing; row counts and row widths
remain dynamic. These changes require no training arguments.
Use `EngramRuntime.close()` before destroying the row groups when explicitly
tearing down a model. Single-node LSA exchange, direct reads, storage replacement,
and MXFP8 prefetch/deferred-gradient/DDP integration have GPU smoke coverage.
128-shard training and end-to-end performance still need qualification.
The striped transport passes four-GPU LSA tests and
eight-GPU tests across two NVLink domains on GB300 with NCCL4Py 0.6.0,
NCCL 2.32.3 and CuTe DSL 4.8.1. These cover mixed LSA/GIN reads and transfers,
empty/skewed requests, slot reuse, storage replacement and byte-exact replay.

`benchmark_engram.py` isolates count exchange, cached registration, barriers,
FP8 row lookup, gradient transfer and repeated-row accumulation. Its runtime
mode includes deduplication, FP8 activation repacking, autograd and deferred
gradient delivery for two embedding modules. It excludes Engram projections,
DDP and the optimizer, so its results are not training iteration times.
Runtime mode uses one physical table per module, one-microbatch lookahead and
both forwards before backward. Dense upstream gradients follow the row-reduction
kernel path used by projection backward; a summed scalar would supply zero
strides and measure the dynamic torch fallback instead.
JSON also reports prefetch/consume payload loads, prefetch/early/pressure/final gradient
exchanges, merge sizes, count collectives, table barriers and registration
checks/metadata gathers, plus prepared and remaining owner-route counts and bytes.
It also counts gradient submissions, pressure/final retirement calls and peak
in-flight batches/gradient capacity. Retirement of pooled CUDA gradients only
releases logical ranges; their physical storage stays resident. Retirement host
time therefore measures bookkeeping rather than GPU completion, and is not a
measurement of the GPU critical path.
Runtime mode batches metadata preparation for the complete schedule; use
`--incremental-metadata` to compare per-lookup preparation with the same payload
lookahead and budget.
Memory fields take the maximum across ranks; `device_used_gib` is sampled at
the end of the measurement, not a continuously sampled device-memory peak.
For a runtime-budget comparison, keep `--workspace-mb=256` fixed and compare
`--buffer-budget-mb=1024` with `--buffer-budget-mb=2048`. Without that optional
override, the runtime budget is four times `--workspace-mb`; changing both at
once also changes transport capacity.
Use the same per-rank CPU/NUMA binding as training for timing comparisons.
For message-granularity sweeps, set `--stripes` to `32`, `8`, `4`, and `1` in separate runs
with the same `--workspace-mb` and `--channels`. Both benchmark modes default to
the production topology choice; `--channels` and `--stripes` explicitly override
it. Small workspaces may reduce the stripe cap further. Training selects the
geometry automatically without a new argument.
Transport mode also measures request, FP8 payload and gradient exchanges against
NCCL, with byte-exact checks. Request/payload timings include a remote-only
variant matching lookup's LSA bypass; NCCL timings include all peers.

Run inside the training container, with registerable CUDA allocations:

```bash
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  examples/deepseek_v41/benchmark_engram.py --output=/tmp/engram-transport.json
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  examples/deepseek_v41/benchmark_engram.py --mode=runtime \
  --backend=symmetric --microbatches=32 --output=/tmp/engram-runtime.json
```

Defaults are 4096 tokens, 24 tables, 256 columns and 125024 rows **per shard**.
The per-GPU table working set stays fixed when changing world size; smaller jobs
therefore have fewer global rows. Runtime mode also accepts `nccl` and `hybridep`
for comparisons. JSON contains warm steady-state samples, the maximum rank's
wall/submission/CUDA times, memory statistics reduced across all ranks, and the
transport's actual LSA/GIN topology. Transport mode records cold initialization
and lookup separately and checks returned bytes against exact references before
timing. Use nodes from different NVLink domains to qualify GIN; node count alone
does not establish the communication path.

For PP/VPP, insert `|` at explicit stage/chunk boundaries. The builder creates
one typed pipeline control group per replica and reuses it for virtual chunks.
Packed batches are staged before P2P; ordinary CP1 batches remain lazy unless
Engram prefetch is enabled. CP uses
`--attention-cp-layout contiguous --linear-cp-layout contiguous` and an existing
SFT packed loader, `--dataloader-inter-document-masking`, or static varlen
scheduling with `--use-varlen-dataset --sequence-packing-scheduler dp_balanced`.
The scheduler path preserves logical and padded prefixes separately and slices
queries contiguously. Dynamic hybrid-CP remains unsupported.

Full recomputation uses `--recompute-granularity full --recompute-method uniform
--recompute-num-layers 1`. Selective mHC recomputation keeps main's existing
interface. Partial graphs use the common `StatefulModule`/`StatefulGraphs`
interfaces. With `--cuda-graph-impl transformer_engine --cuda-graph-modules attn
moe_router`, the existing warmup boundary arms capture on the next real batch;
the pipeline schedule determines each chunk's required graph slots. The explicit
model API (`capture_layers`, `graph_slots`, `graph_backend`) remains available.
Physical V layers capture attention and shared CSA2 outputs; E layers capture
router probabilities and maps. Normalization on E layers, dispatch and experts
remain eager. Engram and mHC aggregation/post-mixing run outside the consumer
graphs, preserving selective mHC checkpoints. Full recompute uses a separate
execution profile. Explicit capture callers must reserve a slot for every
in-flight microbatch. Capture profiles fix geometry, dtype and gradient activity;
packed prefix contents and tokens may change at that geometry.

Local checks use real CPU PyTorch/Gloo. HybridStack parity tests substitute CPU
projections and RoPE storage for TE/CUDA, and compare eager, checkpoint and split
PP outputs/parameter gradients. H100 qualification also covers real FlashMLA/cuDNN attention forward/backward,
native/fused and CP gradient parity, Torch/TE state graphs, PP2/VPP2 overlap,
DP2/EP2/PP2/CP2 training, fused mHC and full recomputation, plus checkpoint save/load.
These checks use synthetic data and do not establish released-model convergence.

Blackwell validation additionally covers real MXFP8 selection, parameter gather,
recompute, explicit layer graphs and distributed training. The integrated stack
(with the MoK dependency from #8210) passed 16-GPU PP2/VPP4/EP8/CP4, 16K packed
training with both BF16 and MXFP8, including overlapping gradient reduction and
parameter gather. Each precision completed 12 iterations without skipped or
non-finite logged steps. Full cross-branch, same-weight gradient parity and
released-model convergence are separate from these training checks.


## MXFP8 configuration

Model precision and indexer precision are independent. For the validated MXFP8
path, add these options to a compatible distributed model configuration:

```text
--bf16
--fp8-recipe mxfp8
--fp8-format e4m3
--fp8-param-gather
--reuse-grad-buf-for-mxfp8-param-ag
--moe-router-padding-for-quantization
--dsa-kernel-backend cudnn
--dsa-indexer-precision mxfp8
```

Use `--use-distributed-optimizer` for distributed parameter updates; the tested
recipe uses Muon with `--muon-coefficient-type deepseekv4`, ten Newton-Schulz
steps, `--overlap-grad-reduce` and `--overlap-param-gather`. BF16-only runs omit
the FP8 recipe, parameter-gather reuse and quantization-padding options and set
`--dsa-indexer-precision bf16`.

For V4.1 head-wise Muon, enable `--muon-split-qkv-per-head` with the default
QKV splitting enabled and `--muon-tp-mode duplicated`. The attention Q projection
and Full/Reindex indexer Q projections split by their own head counts, including
the full content and RoPE width of each head. SWA KV and the Full owner's indexer
K each have one shared head and remain whole matrices. Reuse layers have no
indexer weights. Output, compressor and other linear weights retain whole-matrix
Muon. Without the per-head flag, V4.1 retains whole-projection updates.

This also applies with `--use-layer-wise-distributed-optimizer`, which distributes
whole parameters across DP ranks. The separate `--muon-tp-mode layer_sharded`
algorithm currently rejects split-QKV/per-head Muon. GPU validation of V4.1
per-head updates with distributed optimizer, FP8 parameter gather and checkpoint
resume is still required; the training results above predate per-head support.

For the paper's embedding/prediction-head update, add `--muon-use-sinkhorn` to
`--optimizer muon` (also supported with `adaptive_muon`). This requires EO's
`emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils.sinkhorn_balance`;
early builds with the same `0.5.0a0` version string may not include it. Linear
weights continue to use Muon; norms, biases and other excluded parameters continue
to use `--muon-scalar-optimizer`. Per-head Muon is independent of this flag.

Sinkhorn uses EMA/Nesterov momentum 0.95, 11 alternating row/column L2
normalizations ending on rows, a zero-row threshold of 1e-3, epsilon 1e-20 and
update RMS 0.18 (`--sinkhorn-momentum`, `--sinkhorn-num-normalization-steps`,
`--sinkhorn-zero-row-threshold`, `--sinkhorn-eps`, `--sinkhorn-extra-scale-factor`).
Its groups always have zero weight decay, including under the weight-decay
scheduler, and otherwise follow the embedding/output learning-rate schedule.

V4.1 Engram lookup tables use a 5x learning-rate multiplier by default. Set
`embedding_lr_multiplier` in the Engram JSON to change it (for example, `1.0`
disables the multiplier). Projections and normalization weights keep the base
schedule. The multiplier scales the selected parameter-group schedule, including
nonzero warmup and minimum LR, and is retained in optimizer checkpoints.

Engram follows the model's FP8 configuration. `--fp8-recipe mxfp8 --fp8-format
e4m3` uses TE Linear for its fused key/value projection. Adding `--fp8-param-gather`
also stores the lookup table in rowwise MXFP8; use
`--reuse-grad-buf-for-mxfp8-param-ag` with the existing LayerWise optimizer path.
No additional Engram precision flag is needed. Layers explicitly kept in BF16
keep BF16 Engram storage and projections too.

FP8 lookups exchange E4M3 values and their E8M0 scales together over EP and retain
those bytes as the projection's rowwise GEMM input. The table stores only one
scaling direction. Projection weight gradients need columnwise quantization of
the retrieved batch. Triton kernels gather values/scales directly into the EP
payload, then fuse receive reordering, head concatenation and columnwise
requantization into TE's GEMM buffers without an intermediate BF16 activation.
The rowwise values/scales are preserved exactly; columnwise quantization rounds
through the model dtype as TE does. The single-table path skips table sorting.
A native fallback remains available when Triton is absent, generating only the
needed columnwise quantization. There is no persistent BF16 table or full-table
columnwise copy. Lookup gradients
remain high precision, with repeated rows accumulated in FP32 before casting to
the model gradient dtype. Normalization and gate arithmetic remain FP32.

FP32 master parameters and Sinkhorn momentum follow the existing optimizer path.
Local table storage is padded to multiples of 32; padding is excluded from
Sinkhorn statistics and the logical model/master/momentum checkpoint shapes.
The checkpoint factory supports whole row shards, including LayerWise ownership;
the flattened optimizer checkpoint format is unsupported. Parameter
synchronization among replicas still uses existing BF16 staging and FP8
requantization; the FP8 wire format described above applies to EP lookup results.
Projection scaling follows the existing DSv4 TE MXFP8 recipe, rather than the
inference reference's 32-by-32 weight scaling layout.

CPU/Gloo tests cover FP8 byte transport, row gradients, padding, logical checkpoint
metadata and EP/replica-DP Sinkhorn parity. Blackwell tests cover real TE storage,
fused/native payload and activation parity, projection gradients, recompute,
optimizer copy-back and EP1/EP2 bit-exact replay (including fused scale padding).
The latter tests require GPU qualification; they were not run on the CPU
development host.

Sinkhorn requires TP=1 and no GTP-sharded embeddings. Engram tables carry their
explicit EP row partition: near-zero-row masking uses the global mean row norm,
and column normalization reduces squared norms across all row shards. Empty or
temporarily inactive shards participate without gathering the full table. With
`--use-distributed-optimizer`, each local table shard and its FP32 master/momentum
belong to one replica owner through LayerWiseDistributedOptimizer. Compact and
padded layouts choose the same replica coordinate for every EP shard of a table;
padded layouts also pad peer shards to fit the largest local matrix. This can be
expensive for large vocabularies. Direct MCore callers
must pass `use_sinkhorn_for_embeddings=True` to `tag_params_for_buffer_routing`
before constructing DDP, and set `OptimizerConfig.muon_use_sinkhorn=True` when
constructing the optimizer. Existing LayerWise checkpoint support is reused;
switching an existing Adam embedding checkpoint to Sinkhorn requires a fresh
optimizer state. GPU/distributed training validation is still required.

The paper's remaining optimizer recipe is not selected automatically: set Muon
Nesterov momentum (`--muon-nesterov`), momentum 0.95, weight decay 0.1 and update
scale explicitly. `--muon-scale-mode spectral --muon-extra-scale-factor 0.18`
uses shape-based scaling; it does not explicitly normalize each update to RMS
0.18. Use `--muon-scale-mode rms --muon-extra-scale-factor 0.18` to normalize each
nonzero Newton-Schulz output to actual RMS 0.18 before applying the learning rate.
Per-head Muon normalizes each head independently, and zero updates stay zero.
This mode supports ordinary Muon with TP=1 and no GTP weight sharding, including
LayerWiseDistributedOptimizer; AdaptiveMuon and `layer_sharded` are unsupported.
The default remains `spectral`, and the existing `unit_rms_norm` mode also uses
shape-based scaling. No optimizer state is added; resume with the same scale mode
and factor. AdamW uses beta1=0.9, beta2=0.95 and epsilon=1e-20 in the paper. Add
`--apply-wd-to-norm --weight-decay 0.1` to include normalization weights in weight
decay, including standalone RMSNorm/LayerNorm and TE fused normalization weights.
Engram's fused `q_weight` and `k_weight` carry the generic `is_norm_weight` tag,
so this option also includes them while keeping their AdamW optimizer routing.
This takes precedence over `--apply-wd-to-qk-layernorm`; biases and other vector
parameters retain their standard exemptions, and Sinkhorn groups keep zero decay.
The flag defaults to off. Without `--muon-use-sinkhorn`, embeddings/output heads
retain the scalar-optimizer fallback.

The 16K proxy keeps 24 logical blocks / 48 physical V/E layers, hidden size 5120,
48 experts with Top-6 routing, MBS1 and GBS128. It uses selective
`--recompute-modules mla_up_proj mhc`, `--mhc-recompute-layer-num 2`, and no
CUDA graphs or Engram. It does not measure the full model's 64K candidate-pruning
ratio. The validated environment is GB200, PyTorch nv26.09, Transformer Engine
2.20.2 and cuDNN Frontend 1.29. MoK is an optional, separate dependency; the
individual V4.1 component PRs do not install or embed that backend.


## Performance switches

The optimizations below speed up the 16-GPU 64K proxy on GB300: 40 V/E blocks, hidden size
5120, 48 experts with Top-6 routing, Engram, 64K-token packed sequences, CP16 and EP8, MXFP8,
MoK experts, and transformer_engine CUDA graphs of the attention layers. A training step takes
24.36 s (579 TFLOP/s per GPU) without them and 18.02 s (783 TFLOP/s per GPU) with all of them,
including the run settings below and the opt-in `MCORE_CSA2_CUDNN_INDEXER_LOSS` and
`MCORE_MHC_SP_CUTILE_PROJ_RMS`; the later Engram switches, `MCORE_SINKHORN_FUSED` and the switches
measured end to end below are not in these numbers.

Where a row says "Measured end to end", the saving is the difference of the median step time
(iterations 11-20) between two runs of that proxy on the same four GB300 nodes, one with the row's
switches set and one without; switches that the sentence names as on in both runs were on in both.
Both runs used the settings of the GB300 recipe in `examples/moe_recipes/deepseek_v41_flash/gb300/`
(the CuTe MoK backend with 34/34 communication SMs, an 8,192-token minibatch and a 32,768-token
macrobatch, `--muon-use-syrk`, no recompute), the full-iteration CUDA graph with the symmetric
Engram lookup, `MCORE_CSA2_CUDNN_INDEXER_LOSS`, `MCORE_MHC_SP_CUTILE_PROJ_RMS`,
`MCORE_ENGRAM_FUSED_GATE`, `MCORE_SINKHORN_FUSED`, `MCORE_CSA2_PAD_ROW_CAPACITY=32`, eight
data-loader workers (`--num-workers 8`) and the fused single-pass mHC of hxbai/Megatron-LM PR #2.
The savings are differences of the unrounded medians.

Each switch is an environment variable, read once at import. The optimizations that are on by
default keep training results bit-identical, and their variables are kill switches. Every switch
that is off (or unset) by default is opt-in and does nothing until its variable is set, also where
the last column says it is bit-identical. `MCORE_ROUTER_SAVE_FP32_INPUT` trades memory for time;
the other bit-identical optimizations stay off so that a run that sets none of them computes
exactly what it did before they were added. The debugging and profiling aids
(`MCORE_CSA2_DEVICE_CHECKS`, `MCORE_ROUTER_CHECK_STATIC_TOKENS`, `MCORE_ENGRAM_HASH_CHECKS` and
`MCORE_COMPONENT_NVTX`) are off by default. The cuDNN sparse indexer loss, the cuTile mHC
projection, the fused Engram gate and the fused Sinkhorn step change numerics, so they are opt-in
and off by default too. The router switches (`MCORE_ROUTER_*`,
`MCORE_AUX_LOSS_SCALE_0DIM` and `MCORE_RANDOM_STE_EMPTY_LIKE`) apply to every MoE model, with or
without MoK; the `MCORE_MOK_*` switches apply to the MoK backend only.
Boolean switches accept `1`, `true`, `yes` or `on` and `0`, `false`, `no` or `off` (any case);
any other value, including an empty one, raises a `ValueError` naming the variable. Integer
switches raise one for non-integer values too; `MCORE_CSA2_CANDIDATE_CHUNK_MIB`,
`MCORE_CSA2_PAD_ROW_CAPACITY` and `MCORE_CSA2_REINDEX_CHUNK_ROWS` must also be positive.

| Variable | Default | Kill switch or opt-in | Effect | Bit-identical |
|---|---|---|---|---|
| `MCORE_CSA2_DEVICE_CHECKS` | off | `1` turns the checks on | Device-side validation of packed THD metadata: 17 checks per CSA2 layout build, each a compare/reduce plus a `torch._assert_async` launch, also inside CUDA graphs, where a failing check aborts the CUDA context without a Python stack. It also gates the Q/KV agreement asserts of `validate_packed_inputs`, which the DSv4 and V4.1 attention paths share. Metadata on the CPU is always validated. Off saves about 0.5 s per step at 64K; turn the checks on for new data pipelines and in CI. | Yes: the checks change no tensor |
| `MCORE_ROUTER_FAST_CAST` | on | `0` | Widens the BF16/FP16 router GEMM input and weight to FP32 with an exact, vectorized Triton kernel instead of PyTorch's casting copy. | Yes: the widening is exact |
| `MCORE_ROUTER_FAST_CAST_BLOCK`, `_WARPS`, `_SPLIT` | `4096`, `8`, off | launch tuning | Launch shape of that kernel: elements per program (a power of two from 256 to 65536), warps per program, and the store variant (`_SPLIT` writes each 16-byte input chunk as two 16-byte FP32 stores). An invalid block/warps pair falls back to 4096/8 with a warning. | Yes |
| `MCORE_ROUTER_SAVE_FP32_INPUT` | off | `1` opts in | Saves the router input cast to FP32 in forward for backward instead of casting again there, at the cost of one FP32 copy of the router input per MoE layer and microbatch in flight. | Yes |
| `MCORE_MOK_SKIP_UNROUTED_GRAD_MASK` | on | `0` | Lets MoK skip zeroing the router-weight gradients of unrouted top-k slots when no slot can be unrouted (no capacity factor, hash routing or routing replay) and only Megatron's route adapter reads them. Inactive with a MoK build whose `functional.backward` lacks `zero_unrouted_router_grads`. | Yes: the skipped values are never read |
| `MCORE_ROUTER_STATIC_TOKENS` | on | `0` | Takes the token count of the per-token aux-loss scale from the host (local tokens times the static group sizes) instead of an all-reduce, when every rank holds the same Python-int count and the aux loss is FP32 or FP64. | Yes: the same count |
| `MCORE_ROUTER_CHECK_STATIC_TOKENS` | off | `1` (debug) | Still all-reduces that count and asserts that it equals the host value; adds a host sync per call outside CUDA-graph capture. | Yes |
| `MCORE_MOK_ROUTE_NO_MATERIALIZE_GRADS` | on | `0` | The routing-map conversion for MoK does not materialize zero gradients for its non-differentiable outputs. | Yes |
| `MCORE_AUX_LOSS_SCALE_0DIM` | on | `0` | Forms the aux-loss scale gradient as a 0-dim tensor instead of a `[1]` tensor that autograd reduces. | Yes |
| `MCORE_RANDOM_STE_EMPTY_LIKE` | on | `0` | RandomSTE draws its random logits into `torch.empty_like` instead of a clone. | Yes: the same draws |
| `MCORE_CSA2_SPARSE_PAD_ZERO` | on | `0` restores `masked_fill` | CSA2 zeroes only the THD padding rows in place instead of building masked copies of whole tensors: the attention query, key and output (and, through hooks, their gradients) in forward, and the incoming gradient and LSE rows in backward, which it restores after the kernel. | Yes: the same `+0` values |
| `MCORE_CSA2_PAD_ROW_CAPACITY` | `512` | positive integer | Static number of padding rows one zeroing call handles, which keeps the row list capturable in CUDA graphs; the zeroing work grows with it. More padding rows in one call trip a device assert; raise it or set `MCORE_CSA2_SPARSE_PAD_ZERO=0`. Data with many short documents per microbatch, each padded to the dataset's granularity (a multiple of 2 x CP rows), can exceed 512 rows on one CP rank. | Yes |
| `MCORE_CSA2_FUSED_PAD_MASK` | off | `1` opts in | CSA2's THD padding-row work takes one Triton launch per call, with work that follows the padding rows instead of whole tensors (`megatron/core/ops/attention/csa/padding_rows.py`): the padding-row list (about 15 small kernels before), the zeroing of the listed query and key rows (one launch for both; 8 kernels before), of the attention output, of the backward's q, incoming gradient and LSE with their save and restore (3 launches; 16 kernels before), and of the query and key gradients. The masked copies of x and qr (40 and 10 MiB per layer and microbatch at 64K: a device copy plus a strided `masked_fill` pass each) are made only in the Full and Reindex layers, whose compressor and indexer read them, as one-pass copies, like the gradient of x and the CP boundary KV and its gradient; SWA and Reuse layers no longer make them. Measured on GB300 as CUDA-graph replays at the 64K proxy's per-rank shapes (4096 rows, `MCORE_CSA2_PAD_ROW_CAPACITY=32`, one padding row): 151 us less per SWA or Reuse layer and microbatch, 137 us per Reindex and 173 us per Full layer, and 39 us per padding-row list (11 per microbatch); in a six-layer CSA2 stack at those shapes, forward and backward replayed from one graph, 0.95 to 0.97 ms less (of 22 to 25 ms). Measured end to end: 0.337 s less per step (14.26 instead of 14.60 s). Only contiguous CUDA tensors take the kernels; others keep the ATen ops. | Yes, by test: the same row values (copied as integer words, +0 zeros); kernel inputs, outputs, losses, selections and gradients match bit for bit with the switch off, CP 1 and 2, eagerly and in a CUDA graph |
| `MCORE_CSA2_COPY_KERNELS` | off | `1` opts in | CSA2's own device-to-device copies stop being memcpy nodes of the captured CUDA graph, after which the device idles about 1.3 us against 0.55 us after a kernel: integer metadata that the code has just computed is masked in place instead of through `masked_fill`'s copy (the packed token metadata, the compression layouts, the CP compression layout and its gather map, the CP projection maps and the indexer's visible counts: 12 copies per KV-source layer and microbatch under CP, plus one per index source), the backward lengths are one `torch.where`, the candidate source writes each chunk's Top-K and blocks straight into its output rows, and the shared-KV buffer's head and tail copies (4.3 MB per attention call and direction; 32-64 MB per KV source), the packed causal offsets and the layout's prefix snapshots run as a Triton copy kernel (`megatron/core/ops/attention/csa/device_copy.py`, integer words, as fast as or faster than the memcpy node from 2 KB to 64 MB). In an nsys profile of the 16-GPU proxy these were 5,472 of the 13,859 memcpy nodes per step on CP rank 15 (13.1 ms of node time, about 10 ms of device idle around them): 2,720 go away and 2,752 become kernels. Measured per call on GB300 as CUDA-graph replays at the proxy's per-rank shapes: 1.2-2.0 us less per in-place mask, 1.75 us per backward-length build, 1.1-2.2 us per candidate chunk copy, 0.66 us per 4.3 MB head copy. Measured end to end together with `MCORE_CSA2_FUSED_GROUP_MASKS`: 0.081 s less per step (14.65 instead of 14.73 s). | Yes, by test: the same integer values and copied bits; layouts, maps, indexer inputs, selections and the CSA2 stacks' kernel inputs, outputs, losses and gradients match with the switch off, CP 1 and 2, eagerly and in one CUDA graph (with the Triton indexer loss, the indexer key projection's and key norm's weight gradients vary from run to run even with the switches fixed, so those two are compared to 1e-2 there; with the cuDNN indexer loss every gradient matches bit for bit) |
| `MCORE_CSA2_FUSED_GROUP_MASKS` | off | `1` opts in | The compressor's and the indexer's own row masks (`masked_fill(~valid, 0)` over compressed groups or tokens: the CP halo rows, the ratio-2 pooling inputs and output, the normalized latent, the indexer's key latent, the THD RoPE outputs of the shared KV and the indexer keys, the sequence-major gather of the all-gathered shared KV and indexer K, and the indexer inputs) take `MCORE_CSA2_FUSED_PAD_MASK`'s one-pass `MaskRows` kernel (`padding_rows.py`), forward and backward, instead of a `~valid` kernel, a memcpy node (two for the [C, 1, 512] latents) and a strided `masked_fill` pass. In an nsys profile of the 16-GPU proxy these were 2,976 memcpy nodes per step on CP rank 15 and most of its 32 ms of `masked_fill` kernels: the sequence-major masks alone take 31 us per call on the r2 global KV [32768, 1, 512] and 65 us on r1's [65536, 1, 512]. Measured per call on GB300 as CUDA-graph replays at the proxy's per-rank shapes: 29.6 us less on the r2 global KV, 64.7 us on r1's, 11.0 and 17.9 us on the r2 and r1 indexer K, 6.3-7.6 us per latent or pooling-input mask, 3.0-5.9 us per indexer-key RoPE mask and 4.3 us per halo mask. Both switches together: 339 and 301 us less per forward and backward of a 7-layer CSA2 stack at the proxy's per-rank shapes under CP 4 (ratio 2 and 1, one CUDA graph, of 32-34 ms). Measured end to end together with `MCORE_CSA2_COPY_KERNELS`: 0.081 s less per step (14.65 instead of 14.73 s). | Yes, by test: the same row values (valid rows copied as integer words, +0 elsewhere), forward and backward; the CSA2 stacks' kernel inputs, outputs, losses and gradients match with the switch off, CP 1 and 2, eagerly and in one CUDA graph (with the Triton indexer loss, the indexer key projection's and key norm's weight gradients vary from run to run even with the switches fixed, so those two are compared to 1e-2 there; with the cuDNN indexer loss every gradient matches bit for bit; the key RoPE mask's backward is checked bit for bit by its own test) |
| `MCORE_CSA2_TOPK_PAD_SEGMENTS` | on | `0` | Compact Top-K gives THD padding rows empty key spans, so their tied scores no longer stall the selection launch on the last CP rank. | Yes: real rows keep their spans |
| `MCORE_CSA2_REUSE_INDICES` | off | `1` opts in | Attention metadata that several CSA2 layers share is built once instead of in every layer. Each index source's consumers (its Full or Reindex layer and the Reuse layers after it) get its compact attention indices together with the indices padded and clamped for the kernels, the backward's lengths and the THD padding-row list, built by the first consumer that needs them: Reuse layers no longer compact the already compact indices again (cuDNN compactify) or rebuild the padding-row list (a cumsum, scatter and argmax chain with a `torch._assert_async`). The packed layout's padding-row list, used to zero the query and key padding rows, is built once per forward instead of per layer. Measured per call on GB300 as CUDA graph replays at the 64K proxy's per-rank shapes (`MCORE_CSA2_PAD_ROW_CAPACITY=32`): 83 to 88 us less per Reuse layer forward and backward and 57 us less per layer for the query/key zeroing. Measured end to end together with `MCORE_CSA2_SHARED_KV`: 0.175 s less per step (14.42 instead of 14.60 s). One clamped index copy per index source instead of per layer also saves about 0.3 GB of activations. | Yes, by test: every attention kernel gets the same inputs, and outputs, losses, selections and gradients match bit for bit in cuDNN's deterministic mode |
| `MCORE_CSA2_SHARED_KV` | off | `1` opts in | CSA2 layers that attend to the same shared global KV read one KV buffer, local rows then global rows, instead of concatenating their local KV with the global KV in every attention forward and again in its backward: the first consumer copies the global KV into the tail once per KV source, and each forward and backward copies only its own local KV (4,224 rows at 64K and CP16) into the head before its kernel. Measured as above: 34 to 63 us less per Reuse layer forward and backward (more with the r1 layers' 65,536 global rows than with the r2 layers' 32,768). Measured end to end together with `MCORE_CSA2_REUSE_INDICES`: 0.175 s less per step (14.42 instead of 14.60 s). Costs one buffer the size of the global KV per KV source until its consumers' backward (about 185 MB per microbatch on the proxy). Only a CSA2 state in which the KV source ran shares a buffer; states restored at per-layer graph or recompute boundaries keep concatenating. | Yes, by test: the kernels read the same KV values and the gradient splits as the concatenation's |
| `MCORE_CSA2_SHARED_CP_LAYOUT` | off | `1` opts in | Every KV-source (Full) layer rebuilt the compression layout of its ratio from the forward's packed token layout before its compressor's first GEMM: under context parallelism the CP compression layout (`build_csa2_cp_compression_layout`: the canonical global groups of `for_compression`, the rank's compact local groups and the sequence-major gather map) and the compressor's projection maps (`cp_projection_maps`), 149 small integer kernels and 12 memcpy nodes, 374-389 us per KV-source layer and microbatch on CP ranks 0 and 15 in an nsys profile of the 16-GPU proxy. They depend only on the token layout (the same object in every layer of a forward), the ratio and the halo and local row counts, and the proxy's three ratio-2 KV sources (layers 4, 16 and 28) built the same tensors. With the switch the first KV source of each ratio builds them as before, inside the captured forward, and keeps them on the forward's `CSA2State` (`csa_utils/csa2_shared_layouts.py`); later KV sources of that ratio take the same tensors (without CP: the `for_compression` layout). Nothing writes them in place (the builders' `MCORE_CSA2_COPY_KERNELS` masks run once, on their own temporaries). Removes 2 x 32 builds per step on the proxy: 9,536 kernels (and 768 memcpy nodes without `MCORE_CSA2_COPY_KERNELS`). Measured on one GB300 node (CP4 at the proxy's 4,096 rows per rank, a CSA2 stack with three ratio-2 KV sources and a ratio-1 one, forward and backward replayed in one CUDA graph, A/A-controlled): 292 us less per removed build (247 us with `MCORE_CSA2_COPY_KERNELS` and `MCORE_CSA2_FUSED_GROUP_MASKS`), 282 / 257 us for the build alone at the CP16 shape. Measured end to end: 0.026 s less per step (14.71 instead of 14.73 s). Costs no memory of note (one set of layouts per ratio instead of one per KV source; the cached set, about 1.5 MB for ratio 2 and 2.3 MB for ratio 1 per microbatch at the proxy shape, lives until the `CSA2State` is released). | Yes, by construction and by test: later KV sources read the tensors the first one built from the same inputs; the shared layouts and maps equal per-layer builds field by field, and CSA2 stacks (CP 1 and 2, kernel inputs recorded) and chained V4.1 TransformerLayers with both ratios (CP 1, 2 and 4, main_grad) give bit-identical outputs, losses, selections and gradients, eagerly and in one CUDA graph, with `MCORE_CSA2_COPY_KERNELS` and `MCORE_CSA2_FUSED_GROUP_MASKS` off and on |
| `MCORE_MHC_SP_FUSED_GRAD_ADD` | `exact` | `0` | One kernel sums the three gradients of each single-pass mHC residual input, rounding after each add in the order autograd accumulates them. `fp32` rounds the FP32 sum once instead (opt-in). | `exact`: yes; `fp32`: no |
| `MCORE_CSA2_CANDIDATE_CHUNK_MIB` | `152` | `32` restores the old budget | Score budget per dense-scorer launch of the candidate-source layer, in MiB: fewer, fuller launches for about 120 MiB more transient memory per call. | Yes: rows are scored independently |
| `MCORE_CSA2_MXFP8_NATIVE_H32` | on | `0` pads H32 to H64 | cuDNN's MXFP8 selection scorers take H32 indexer heads natively instead of zero-padded to H64. | Yes, by test: scores and selections match bit for bit with the validated cuDNN Frontend |
| `MCORE_DSV4_GROUP_PROJ_BMM` | on | `0` restores `einsum` | The non-TE grouped output projection runs as strided-batched GEMMs on the token-major tensors, without layout copies. TE BatchedLinear is unchanged. | Yes, by test: cuBLAS picks the same GEMM algorithms |
| `MCORE_DSV4_CP_HALO_ASYNC` | off | `1` opts in | With context parallelism, every DSv4 attention layer receives the 128 hidden rows left of its token block from the previous CP rank and sends its last 128 to the next (a 1.3 MB SendRecv per layer and microbatch at hidden size 5120, and one for their gradient in backward), and waited for that SendRecv right after launching it, before the Q projections. With the switch the wait moves to the first reader of the rows, the `torch.cat` in front of `linear_kv_proj`, so `q_down_proj`, `q_layernorm` and `q_up_proj` overlap the forward SendRecv; the gradient SendRecv starts as soon as the rows' gradient is complete (after the KV projection's backward) and is joined after the Q projections' backward, where its result is added to the input gradient. The SendRecv still runs on the CP communicator's NCCL stream; only the join (an event wait) moves. With `mla_up_proj` recompute the forward join comes before the checkpoint, so only `q_down_proj` and `q_layernorm` overlap it. In an nsys profile of the 16-GPU proxy the 2,560 halo SendRecvs per step hold every CP rank's main stream: 103 ms on CP rank 15 and 191 ms on rank 0 (most of rank 0's is waiting for rank 1); each uses 2 NCCL channels, because NCCL gives every P2P peer of the 16-rank CP communicator 32 / 16 channels. On one GB300 node, three real V4.1 attention layers at the proxy's per-rank shape (4,096 tokens, MXFP8, CP4 restricted to 2 NCCL channels per peer as in the 16-rank communicator, forward and backward replayed from a CUDA graph) ran 62-70 us faster per layer and microbatch, and 75-81 us with CP8 over two nodes. Measured end to end: 0.096 s less per step (14.50 instead of 14.60 s). Costs no memory beyond keeping the 1.3 MB halo buffers a few hundred microseconds longer. Works eagerly and with `--cuda-graph-impl full_iteration`. | Yes, by test: the same SendRecvs carry the same rows; outputs, indexer losses and gradients of V4.1 attention stacks match bit for bit (CP2 and CP4, MXFP8 and BF16, with and without `mla_up_proj` recompute, eagerly and replayed from one CUDA graph) |
| `MCORE_DSV4_CP_SHARED_ROPE_POSITIONS` | off | `1` opts in | With context parallelism, the fused Q and KV RoPE of every DSv4 attention layer looked up their rows' positions within the packed sequences (`cp_utils._thd_cp_position_ids`: arange, searchsorted, clamp, two gathers, compares, where), 14 small kernels for the 4,096 Q rows and 14 more for the KV rows (the 128 halo rows, then the same local rows), in every layer and microbatch: 28 of the 61 kernels of `comp:qkv_proj`, 51 us per layer and microbatch in an nsys profile of the 16-GPU proxy (66 / 65 ms per step on CP rank 15 / 0, 35,840 kernels). A row's position depends only on the packed prefixes and the row, which all layers of a forward share. With the switch the KV rows' positions are computed once per `CSA2State` (once per microbatch's forward of the stack) and the Q rows' are a view of them, as are the CP output-RoPE positions. Measured on one GB300 node (CP4 at the proxy's 4,096 rows per rank, an 8-layer stack of whole V4.1 attention layers with TE MXFP8 linears and the measured config's attention switches, forward and backward replayed in one CUDA graph): 59.7 us less per layer (210 fewer kernels in 8 layers). Measured end to end together with `MCORE_DSV4_CP_HALO_KV_BUFFER`: 0.138 s less per step (14.46 instead of 14.60 s). Costs no memory (one 17 KB position vector per microbatch instead of two per layer). | Yes, by test: the RoPE kernels read the same positions; outputs, indexer losses and all gradients, main_grad included, match bit for bit (CP 1, 2 and 4, MXFP8 and BF16, with and without `mla_up_proj` recompute, with the halo switches off and on, eagerly and in one CUDA graph) |
| `MCORE_DSV4_CP_HALO_KV_BUFFER` | off | `1` opts in | With context parallelism, the KV projection of every DSv4 attention layer reads the 128 hidden rows received from the previous CP rank (the halo) followed by the 4,096 local hidden rows, and `torch.cat` built that input in every layer and microbatch: a 43 MB copy, 17 us per layer and microbatch, 22 ms per step in an nsys profile of the 16-GPU proxy. With the switch the layer's input RMSNorm (TE `RMSNorm`: the same `rmsnorm_fwd`/`rmsnorm_bwd` calls with the same arguments) writes its output into rows 128.. of one 4,224-row buffer (`DSv4HybridAttention.norm_input_into_halo_buffer`, called by `TransformerLayer._run_input_layernorm`), the halo exchange receives into rows 0..127, and the KV projection reads the buffer in place; its backward hands on the two row ranges of the gradient, as the concatenation's does. The halo receive buffer is then zero-filled only on CP rank 0, which receives nothing. Works with `MCORE_DSV4_CP_HALO_ASYNC` on or off, with `mla_up_proj` recompute, eagerly and with `--cuda-graph-impl full_iteration`; other input norms (LayerNorm, fused-residual, checkpointed or offloaded input norms) keep the concatenation. The norm module's `__call__` is bypassed, so the path publishes the norm weight itself (`ensure_params_ready`, as DDP's forward pre-hook would under `--overlap-param-gather`); other module hooks of the norm (Megatron-FSDP unsharding, TE CPU offloading, activation logging) do not run, so do not use the switch with those. Measured as above: 13.9 us less per layer. Measured end to end together with `MCORE_DSV4_CP_SHARED_ROPE_POSITIONS`: 0.138 s less per step (14.46 instead of 14.60 s). Saves the 43 MB concatenation per layer (transient); the buffer is the norm output plus the 1.3 MB halo it replaces. | Yes, by test: the norm writes the same values (output, input and weight gradients equal TE `RMSNorm`'s bit for bit), and the KV projection reads the same rows; outputs, indexer losses and all gradients, main_grad included, match bit for bit (same cases as the row above, and under DDP with the distributed optimizer and `overlap_param_gather` after an optimizer step) |
| `MCORE_DSV4_SHARED_INPUT_QUANT` | off | `1` opts in | DSv4 attention quantizes the output h of its input norm to MXFP8 once for the query down-projection (wq_a) and the KV projection (wkv). Each TE `Linear` quantized its own input, row-wise for its forward GEMM and column-wise (kept for its weight-gradient GEMM): h [4096, 5120] for wq_a (12.8 us per layer and microbatch in an nsys profile of the 16-GPU proxy) and, under context parallelism, the 128 halo rows followed by h, [4224, 5120], for wkv (19.6-20.0 us, 25 ms per step: it runs after the wq_b GEMM, when h has left the L2 cache). With the switch, wq_a's quantization of h (TE's own quantize call with wq_a's quantizer and usages) writes into rows 128.. of MXFP8 buffers sized for [halo; h]; wkv, whose input is the halo rows in front of h's memory (`MCORE_DSV4_CP_HALO_KV_BUFFER`) or h itself without CP, quantizes only the 128 halo rows once the halo exchange has landed and interleaves the two blocks' column-wise scale tiles (one 676 KB `torch.cat`). MXFP8 scales cover 32-element blocks (a row-wise scale one row, a column-wise scale 32 rows) and the halo is whole 128-row tiles of the GEMM-swizzled scale layout, so h's row-wise data, column-wise data and row-wise scales are a contiguous row range of [halo; h]'s, and TE dispatches the same kernel for h, the halo and [halo; h]. TE gets the shared quantization through a stand-in for its input quantizer in exactly those calls (`megatron/core/extensions/te_shared_input_quantization.py`: forward pre-hooks of the two modules arm the call, a wrapper of TE's `_linear_forward_impl` swaps the quantizer for it; the BF16 inputs, the autograd graph and TE's backward are unchanged). Under CP without the halo KV buffer (wkv's input is then a `torch.cat` copy), under `mla_up_proj` recompute, with `save_original_input` (input-norm recompute), BF16, TE's own FSDP (`fsdp_group`), TE CPU offloading or delayed wgrad both layers quantize as before (Megatron-FSDP and Megatron's fine-grained activation offloading are not checked). Nothing may write h in place between the two projections: wkv's call is matched to wq_a's quantization by data pointer and size. Measured on one GB300 node at the proxy's per-rank shape, CUDA-graph replays: the QKV projections of one layer-microbatch 5.6-6.7 us faster (the 17.7-18.0 us wkv quantize replaced by the 5.1 us halo quantize and the 2.5 us interleave; wkv's forward GEMM now reads h's FP8 rows from DRAM, +2.1 us), an 8-layer V4.1 attention stack under CP4 with the measured configuration's switches 5.1-6.7 us per layer. Measured end to end with `MCORE_DSV4_CP_SHARED_ROPE_POSITIONS` and `MCORE_DSV4_CP_HALO_KV_BUFFER` on in both runs: 0.011 s less per step (14.45 instead of 14.46 s). Saves memory: both layers keep one shared column-wise copy for backward, 20 MiB (4096 x 5120 bytes) less per attention layer and microbatch in flight (-160 MiB per 8 layers measured, about -800 MiB at the end of a microbatch's forward on the proxy). Works with `MCORE_DSV4_CP_HALO_ASYNC`, `MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE` and MXFP8 primary weights on or off, eagerly and with `--cuda-graph-impl full_iteration`. | Yes, by test: every byte of both quantizations (FP8 data and swizzled scales; with -0.0, subnormals and block maxima on E8M0 boundaries) equals TE's own quantization of each input; outputs, input gradients and main_grads of TE linear pairs, and outputs, indexer losses, gradients and main_grads of V4.1 attention stacks (a single layer and six chained layers; CP 1, 2 and 4; MXFP8 primary weights with the swizzle cache off and on, BF16 weights, BF16; the halo switches above off and on; cuDNN norms) match bit for bit, eagerly and replayed from one CUDA graph (with the non-default Triton indexer loss the indexer key projection's and key norm's weight gradients are compared to 1e-2: they vary run to run with the switch fixed); not tested under TE per-layer CUDA graphs |
| `MCORE_CSA2_DEFER_KV_GATHER_WAIT` | off | `1` opts in | With context parallelism, each CSA2 KV source (the proxy's four Full layers) all-gathers its indexer keys and then its global KV over the CP group (the global KV: 33.6 MB per gather at 64K CP16 for the ratio-2 layers, 67 MB for ratio 1), and `_shared_global_attention` waited for both before the layer's indexer, which reads only the indexer keys. The global KV's gather starts when the indexer keys' ends (one NCCL stream; the first gather absorbs the ranks' arrival skew), so every CP rank then idled for its transfer: in an nsys profile of the 16-GPU proxy 86 us per gather for the ratio-2 layers and 137 us for ratio 1, of which 73 and 115 us exposed, 10.7 ms per step on every profiled CP rank (0-3 and 12-15). With the switch the layer joins only the indexer keys before the indexer; the global KV is joined, put into sequence-major order and packed after the indexer (`csa_utils/csa2_kv_gather.py`), so its transfer runs under the indexer's query and head-weight projections and the scoring. The backward keeps its order of collectives and the work between them. Only KV sources that also select (every Full layer of the proxy). Measured on two GB300 nodes (CP8, an 8-layer stack of whole V4.1 attention layers with the measured configuration's attention switches plus `MCORE_CSA2_COPY_KERNELS` and `MCORE_CSA2_FUSED_GROUP_MASKS`, forward and backward replayed in one CUDA graph, 200 interleaved replays, paired differences of the per-replay critical path): 67 us less per replay with two KV sources (A/A control of two identical captures: 21 us), the gathers' exposed time 45 -> 3 us (ratio 2) and 69 -> 9 us (ratio 1) per gather in the trace (the benchmark's effect varied between runs: 18-19 us per replay at CP4 and CP8 with 30-60 replays, 67 us with 200 replays). Measured end to end together with `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER`: 0.023 s less per step (14.71 instead of 14.73 s). No extra memory: the gathered tensor waits for its join in place of the sequence-major copy that existed during the indexer before. | Yes, by test: the same collectives carry the same tensors in the same order, and every kernel reads the same values; outputs, indexer losses, all gradients and main_grad match bit for bit (V4.1 attention stacks at CP2 and CP4, ratio 1 and 2, MXFP8 and BF16, with the CP halo, measured CSA2, shared KV, `MCORE_CSA2_COPY_KERNELS` and `MCORE_CSA2_FUSED_GROUP_MASKS` switches off and on, eagerly and replayed from one CUDA graph; the CSA2 CP2 stacks' attention kernel inputs) |
| `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER` | off | `1` opts in (implies `MCORE_CSA2_DEFER_KV_GATHER_WAIT`) | In the backward of a CP KV source, the global KV's reduce-scatter (the gather's backward) ran synchronously after the indexer projections' backward (the head-weight and query projections' weight-gradient GEMMs, their MXFP8 quantization and the query RoPE, 58 us) and the indexer keys' sequence-major backward (24 us; 40 us for ratio 1): 89 us per layer and microbatch between the global KV's gradient being complete and its reduce-scatter's launch (11.4 ms per step, the same on CP ranks 0 and 15 in an nsys profile of the 16-GPU proxy), after which the reduce-scatter held every rank (24.7 ms per step exposed on CP rank 15, 60-68 ms on ranks 0-3, which wait for the later ranks). With the switch the gather's autograd node is created where it is joined, after the indexer, and its backward launches the reduce-scatter asynchronously, with the wait at its consumer (the `defer_reduce_scatter_wait` edge DSv4 CSA uses since #5691), so autograd, which runs the newest ready node first, launches it before the indexer projections' and the indexer keys' backward; those 89 us then run while it is in flight, and it starts and ends that much earlier on every rank. The Q/KV projections' backward still runs after the RoPE and compressor backward, which wait for the reduce-scatter: its autograd nodes are older, and moving them in between needs the compressor to run before the Q projections in the forward. Measured as above: 112 us less per replay than `MCORE_CSA2_DEFER_KV_GATHER_WAIT` alone (179 us less than both off), the global KV's reduce-scatter overlapping the indexer's weight-gradient GEMMs, quantization, RoPE backward and sequence-major backward in the trace. Measured end to end together with `MCORE_CSA2_DEFER_KV_GATHER_WAIT`: 0.023 s less per step (14.71 instead of 14.73 s). Keeps the reduce-scatter's input gradient (33.6 MB, 67 MB for ratio 1) about 0.1 ms longer. | Yes, by test: the same reduce-scatter of the same gradient, waited for before its first reader; the same tests as the row above, which also check that the reduce-scatter is launched before the indexer query's backward and waited for after the indexer keys' reduce-scatter |
| `MCORE_CSA2_EARLY_COMPRESSOR` | off | `1` opts in (acts only with `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER`) | With `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER`, the backward of a CP KV source launches the global KV's reduce-scatter, runs the indexer projections' and indexer keys' backward, reduce-scatters the indexer keys synchronously (queued behind the first on the CP communicator) and waits before the RoPE, project_keys and compressor backward. The backward of the DSv4 wrapper's Q and KV projections (wq_b's MXFP8 gradient quantization, dgrad and side-stream wgrad, ~0.3 ms per layer and microbatch at the proxy shape; wkv, the query and KV norms and RoPEs, ~0.08 ms) reads neither reduced gradient but ran only after that wait: autograd runs the newest ready node first, those nodes were created before the compressor's, and no backward-only change can make a node wait for older ones. With the switch `DSv4HybridSelfAttention.get_query_key_value_tensors` runs the compressor stage of a CP KV source that selects right after wq_a and the query norm, before wq_b (`csa_utils/csa2_early_compressor.py`): CSA2's input masks, the CP halo join, the compressor, project_keys, the global KV's RoPE, both reduce-scatter wait edges and both shared-K gathers (the indexer keys' now also launched without an autograd node, which its join creates, so its reduce-scatter is asynchronous too); `CompressedSparseAttention2.forward` takes the masked inputs and `_shared_global_attention` joins the gathers where it did. Autograd then runs the global KV's reduce-scatter launch, the indexer projections' backward, the indexer keys' reduce-scatter launch, the KV and query up-projections' backward (now newer than the wait edges), the waits, and only then the compressor's backward, the halo's gradient exchange, the query norm and wq_a. In the forward both gathers now run under wq_b, the KV projection and the attention's prologue (the indexer keys' gather was joined right after its launch); the halo exchange is joined after wq_a, the query norm and the masks instead of after wq_b, and its gradient exchange overlaps the query norm and wq_a's backward instead of wq_b's. Only KV sources that also select (the proxy's four Full layers), with grad, THD input and the fused kernels, not under `mla_up_proj` recompute, and for the forward's first CSA2 layer only if a packed layout already exists (otherwise its own forward builds one). Measured on two GB300 nodes (CP8, the 8-layer stack of whole V4.1 attention layers at the proxy's per-rank shape with the measured configuration's attention switches, forward and backward replayed in one CUDA graph, 200 interleaved replays, paired differences of the per-replay critical path): 306-425 us less per replay with two KV sources than `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER` alone (four captures in two runs; A/A controls of two identical captures: 22-30 us; 632-639 us at CP4 on one node); in the trace the critical rank's exposed CSA2 collectives fell from 334 to 43 us per replay (the indexer keys' gathers and both reduce-scatters of both KV sources now run under wq_b's forward and its quantize, dgrad and wgrad backward); ranks that run ahead wait longer at the halo exchanges instead, off the critical path. Measured end to end with `MCORE_CSA2_DEFER_KV_GATHER_WAIT` and `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER` on in both runs: 0.016 s less per step (14.69 instead of 14.71 s). Memory: the gathered shared K (42 MB per ratio-2 KV source at 64K CP16, 84 MB for ratio 1) is allocated before wq_b's forward instead of after the compressor, and in the backward the reduce-scatters' input gradients (the same size) are held through the Q/KV projections' backward (~0.45 ms instead of ~0.1 ms); the eager peak of the benchmark's step did not change. | Yes, by test: the same kernels on the same values and the same collectives in the same order on the CP communicator; the only gradient sums whose order changes (the halo rows' two) have two terms; outputs, indexer losses, all gradients and main_grad of V4.1 attention stacks match `MCORE_CSA2_EARLY_KV_REDUCE_SCATTER` alone and everything off bit for bit (CP2 and CP4, ratio 1 and 2, MXFP8 and BF16, with the CP halo switches, `MCORE_DSV4_SHARED_INPUT_QUANT`, `MCORE_DSV4_WQA_DGRAD_ACCUMULATE`, `MCORE_DSV4_WQB_WGRAD_OVERLAP`, the measured CSA2 switches, `MCORE_CSA2_COPY_KERNELS` and `MCORE_CSA2_FUSED_GROUP_MASKS` off and on, eagerly and replayed from one CUDA graph), and the order is checked |
| `MCORE_ENGRAM_FUSED_HASH` | on | `0` | One Triton kernel computes the Engram table addresses after the CP halo exchange (token-map lookup, n-gram history with document and mask boundaries, products, XOR, modulo and offsets) instead of about 64 small PyTorch kernels per microbatch. Per call at 4096 tokens per rank, 2 Engram layers and CP4 on GB300: about 0.28 ms instead of 0.70 ms eager, and 0.03 ms instead of 0.15 ms of GPU time in a CUDA graph; the unchanged halo exchange is most of the rest. CPU tensors keep the PyTorch arithmetic, and so do a kernel specialization first used inside CUDA-graph capture and one that fails to compile, each with one warning. | Yes, for token ids inside the Engram token map; PyTorch indexing rejects other ids, the kernel hashes them as compressed id 0 (see `MCORE_ENGRAM_HASH_CHECKS`) |
| `MCORE_ENGRAM_HASH_CHECKS` | off | `1` (debug) | Before each fused Engram hash, asserts on the device that every token id indexes the Engram token map: two compares, an AND, a reduction and a `torch._assert_async` launch (five small kernels) per microbatch, also inside CUDA graphs, where a failing check aborts the CUDA context without a Python stack. Turn it on for a new tokenizer or token map. | Yes: the check changes no tensor |
| `MCORE_CSA2_CUDNN_INDEXER_LOSS` | off | `1` opts in | Computes the sparse indexer loss with cuDNN Frontend's DSA kernels instead of Triton, about 0.6 s per step faster at 64K. Inputs it does not support keep Triton, with one warning per reason; it needs an SM10x GPU, cuDNN Frontend's DSA wrappers, a BF16 H32/D128 indexer and at most 2048 Top-K slots, among other checks. | No: the score gradient is rounded to BF16, and dK accumulates with unordered FP32 adds (not reproducible run to run) |
| `MCORE_MHC_SP_CUTILE_PROJ_RMS` | off | `1` opts in | Single-pass mHC computes its mapping projection and RMS with cuTile split-K kernels instead of Inductor and TF32 cuBLAS on an FP32 copy, where the backend policy selects cuTile and the residual qualifies (aligned, K = n * hidden >= 8192); other residuals warn and keep Inductor. | No: TF32 MMAs on the residual dtype and merged FP32 gradients |
| `MCORE_ENGRAM_FUSED_GATE` | off | `1` opts in | Engram's context gate (the RMS-normalized key/hidden dot product, signed-square-root sigmoid gate and gated value add over the mHC streams) runs as one Triton forward kernel and three backward kernels instead of about 80 eager FP32 kernels, and keeps only its BF16 inputs and four FP32 values per token and stream for backward. With MXFP8 tables, the projection's padded output goes in whole, so backward makes no slice copy of its gradient. Deterministic run to run and capturable in CUDA graphs. Measured on the isolated gate at the proxy shape (4096 tokens, 4 streams of 5120, GB300): about 4.7 ms less GPU time and 680 MiB less activation memory per Engram layer and microbatch; not part of the step times above. Without Triton, or on the CPU, the eager gate runs. | No: its FP32 sums run in another order than the eager gate's (deterministic run to run) |
| `MCORE_SINKHORN_FUSED` | off | `1` opts in | The Sinkhorn optimizer step of Engram tables and of the embedding and output matrices (Nesterov momentum, row masking, alternating row and column normalization, update) runs as K + 2 Triton passes over the FP32 gradient and momentum (K = 5 column/row pairs with the recipe's 11 normalization steps) instead of about 60 eager operations (about 40 for a whole matrix), most of them on full-size FP32 tensors: it keeps U = diag(a) G diag(b) as row and column factors (rebalanced by an exact power of two after every column step, so that they do not drift out of the FP32 range as the normalization steps add up), so it neither materializes the Nesterov value, the balanced update nor its square, and fuses the momentum and parameter updates into the first and last passes. It issues the same all-reduces as the reference, with the same shapes (a 0-dim FP32 sum, then K of the [1, C] column sums over the row-shard group), adds no host synchronization, and is deterministic run to run. Measured on GB300 for one 6.0M x 256 FP32 Engram shard: 14.7 ms instead of 88.2 ms per step (15.0 ms instead of 88.6 ms with four ranks all-reducing), and 78 MiB instead of 17.4 GiB of transient memory; 129,280 x 5,120 embedding: 7.3 ms instead of 30.4 ms. Not part of the step times above; on the 16-GPU proxy with the full-iteration CUDA graph, the static Engram lookup and `MCORE_ENGRAM_FUSED_GATE`, a step takes 16.05 s instead of 16.17 s and 17 GiB less device memory, which leaves room to drop the `--recompute-*` run settings below: 15.87 s per step. The first step also compiles its Triton kernels. Other parameters (not FP32 CUDA, weight decay, weight-update hooks or overridden update functions, rows wider than 8192) keep the reference step, in their original order. | No: momentum is bit-identical; the update agrees with the reference to a few ulps (products of factors instead of a chain of divisions, sums in another order), except in a row whose norm before balancing lies within a few ulps of the masking threshold, which either path may mask |
| `MCORE_MUON_FUSED_ELEMENTWISE` | off | `1` opts in | The Muon step of each matrix with RMS scaling (`--muon-scale-mode rms`) does its elementwise work in five Triton passes instead of about 20 PyTorch kernels: the momentum and Nesterov updates in one pass, the Newton-Schulz prenormalization fused with the BF16 cast, the maximum of the last BF16 iterate (an exact integer atomic maximum), the squares that the RMS mean reduces, and one pass that applies the weight decay and the scaled update straight from the BF16 iterate, transposing it through register tiles where Newton-Schulz ran on the transpose (the expert fc2 matrices, which PyTorch updated with strided kernels). The Frobenius norm, the mean and the Newton-Schulz GEMMs stay the reference's PyTorch and Emerging-Optimizers calls on identical tensors; the passes launch through cached compiled handles. About 48 instead of 116 bytes of HBM traffic per element. On the 64K proxy a rank's 267 Muon matrices nearly all have 6.5M to 42M elements (240 are expert fc1 and fc2), where each elementwise kernel is bandwidth-bound, so multi-tensor (foreach) launches would not help; the fused passes cut the traffic instead. Measured on one GB300 for CP rank 0's 267 matrices with the recipe's settings, steps interleaved with the reference: 652 instead of 708 ms per optimizer step (56 to 60 ms less in three runs; elementwise kernels 51 instead of 133 ms, but the GPU is power-limited during Newton-Schulz and, without the memory-bound passes, its SM clock drops from about 1,800 to 1,700 MHz, so the GEMMs take about 26 ms longer). Measured end to end: 0.050 s less per step (14.57 instead of 14.62 s). Uniform per-head QKV splits are fused as batches of heads. Spectral scaling, L2 weight decay, TP or GTP sharding, projection-split QKV, update hooks and overridden update functions keep the reference step, in their original order. The first step compiles the kernels. | Yes, by test: parameters, momentum buffers, Adam states and MXFP8 weights bit for bit (each pass does the reference's IEEE operations on the same operands; see `muon_fused.py`) |
| `MCORE_MUON_SYRK_FIXED_CONFIGS` | off | `1` opts in | With `--muon-use-syrk` (`MUON_SYRK=1` in the launcher), the two symmetric products of every Newton-Schulz step (X X^T and A A^T) run Emerging-Optimizers' Triton SYRK kernels with one fixed launch configuration per tuning key (N, K, TRANS) from a table measured on GB300 (`muon_syrk_configs.py`; all 29 keys of the proxy's 16 ranks, 23 for the matrix kernel and 6 for the per-head batch kernel) instead of Triton's per-key autotune: during the call the autotuner holds a one-entry candidate list, which Triton launches without timing. The autotune compiles and times up to 180 candidates per key in the first optimizer step and never stores the result (every candidate has a `pre_hook`), so on the proxy the first iteration took 325 s longer with a warm Triton cache (`DSV41_TRITON_CACHE_DIR`) and 1,194 s longer with a cold one (303 s and 300-341 s in other runs of the proxy), its compiled candidates stay alive (2.07M instead of 1.76M objects for the garbage collector, 1.4 GB more host memory) and every later `--manual-gc` collection took 0.11-0.15 s longer. The table's configurations were picked from timings of every candidate under sustained load, at the GPU's power cap, as in the training's Newton-Schulz phase; replaying four ranks' Muon matrices on one GB300 (all GPUs at once), a step's Newton-Schulz took 27-41 ms less than with cuBLAS and 9-29 ms less than with the autotune's own picks, and the first step compiled the table's configurations in about 12 s (cold cache). On two GB300 nodes with the proxy's run settings at CP8 and 32 experts, the first iteration took 18.7 s longer with a cold Triton cache and no longer with a warm one (against 303 s longer with the autotune), a collection no longer, and a step 66-75 ms less (medians) than without SYRK. Measured end to end together with `MCORE_MUON_SYRK_BY_SHAPE`: 0.071 s less per step (14.53 instead of 14.60 s). Keys outside the table, GPUs without a table, and entries that no longer match a candidate of the installed Emerging-Optimizers keep the autotune. | Fixed vs autotuned SYRK: yes, by test, whenever the autotune picks the same configuration; on GB300 the other candidate configurations tested gave identical bits too (the kernels accumulate K in the same order whatever the tile; `test_candidates_give_the_same_bits`), so against a `--muon-use-syrk` run, whose autotune may pick any candidate, the table changes speed only. SYRK vs cuBLAS: bit-identical updates for every proxy input with N >= 128 on GB300 (measured), different rounding for the N <= 48 inputs, with the same error against FP64 (relative 0.6-1.1%) |
| `MCORE_MUON_SYRK_BY_SHAPE` | off | `1` opts in | With `--muon-use-syrk`, the Newton-Schulz inputs listed for the GPU (`CUBLAS_SHAPES` in `muon_syrk_configs.py`) take the cuBLAS steps instead of SYRK. A SYRK step launches two Triton kernels from Python (four TMA descriptors each, the autotuner, the launch), 60-75 us of host time per kernel, so below N of about 4096 the step waits for the host: in a rank's optimizer step on GB300, the 123 expert fc2 inputs [2304, 5120] take 179 ms with SYRK and 119 ms with cuBLAS (host time equal to GPU time), and every input with N up to 2304 is slower with SYRK, while the 124 expert fc1 inputs [4608, 5120] take 404 instead of 490 ms. The three listed inputs with N <= 48 (router [48, 5120], indexer weights_proj [32, 5120], mHC mapping_proj [24, 20480]) keep SYRK all the same (`KEEP_SYRK_SHAPES`, logged once): their cuBLAS steps round differently, and the switch must keep the bits of a `--muon-use-syrk` run; with SYRK they cost about 8 ms more per step (3.0, 0.7 and 4.5 ms). With both switches, SYRK runs for [4608, 5120], [4096, 8192], [5120, 8192], [6144, 25600] and those three; replaying four ranks' Muon matrices on one GB300 with the three on cuBLAS as well, a step's Newton-Schulz took 92-103 ms less than with cuBLAS (551-578 instead of 647-681 ms), against 27-41 ms less with SYRK for every input. On two GB300 nodes with the proxy's run settings at CP8 and 32 experts (160 expert fc1 matrices per GPU instead of 122-124), a step took 122-134 ms less (medians of iterations 4-10, 11-20 and 21-30, same nodes) than without SYRK. Measured end to end together with `MCORE_MUON_SYRK_FIXED_CONFIGS`: 0.071 s less per step (14.53 instead of 14.60 s). Inputs not in the list keep SYRK; TP-sharded inputs and `LayerShardedMuon` are not routed. | Against `--muon-use-syrk` alone (SYRK for every input): yes on GB300. The inputs routed to cuBLAS (N >= 128) give the SYRK steps' bits (both accumulate K in the same order; by test, `test_routed_inputs_match_syrk_steps`, which depends on cuBLAS's kernel choice), and the N <= 48 inputs keep SYRK. Against `MUON_SYRK` unset (cuBLAS for every input): the routed inputs by test; the four unlisted SYRK inputs also gave cuBLAS's bits on GB300 (measured on random inputs); the three kept N <= 48 inputs differ (router, indexer weights, mHC projection: cuBLAS splits K), with the same error against FP64 |
| `MCORE_MUON_STEP_REORDER` | off | `1` opts in | With `MCORE_MUON_FUSED_ELEMENTWISE`, the fused Muon step initializes every parameter group's state first and then updates a rank's matrices in a "spread" order of their estimated GPU time (`muon_step_order.py`: Newton-Schulz flops at a GB300 rate plus the elementwise passes; the heaviest matrix first, then the heaviest remaining one while the running sum of GPU time is below the straight line to the total, else the lightest remaining one; cached per parameter list) instead of the LayerWise order (each group by size, smallest first: small dense matrices, then expert fc2, then expert fc1). The eager optimizer step runs after the training step's CUDA graph, and the GPU only executes what the host has issued: a matrix costs the host 0.7-2 ms of launches whatever its size, while its GPU time ranges from 0.01 ms (router) over 1 ms (expert fc2) and 3.5 ms (expert fc1) to 25 ms (Engram wkv). In today's order the GPU waits for the host behind the small matrices at the start (the clip's pass over the gradients, queued ahead of them, hides most of that) and the host blocks on the full launch queue behind the fc1 matrices at the end; the spread order starts with a long job and mixes GPU-heavy and host-heavy matrices throughout, so the queue neither runs dry nor fills up. Measured end to end together with `MCORE_MUON_CLIP_FOLD`, with `MCORE_MUON_FUSED_ELEMENTWISE` on in both runs: 0.114 s less per step (14.45 instead of 14.57 s). Replaying four 16-GPU ranks' Muon phase at a time on one GB300 (gradient norm, clip and fused step with `--muon-use-syrk`, `MCORE_MUON_SYRK_FIXED_CONFIGS` and `MCORE_MUON_SYRK_BY_SHAPE`; 8 ranks; interleaved with an A/A control within 2 ms): -1 to +2 ms per step alone (the replayed phase is GPU-bound at the bench's host speed), 2-4 ms on top of `MCORE_MUON_CLIP_FOLD` (whose removal of the clip pass exposes the host-bound start); with 0.3 ms more host time per matrix (a slower host) 21 ms alone and 27 ms with the fold for the slowest rank, where the fold alone gains nothing; under nsys (a slower host too) the GPU idle of the phase fell from 13-32 ms to 9-10 ms per GPU (the gaps between back-to-back launches). A longest-first order was measured and dropped: with a slower host it filled the launch queue early and cost the rank with the Engram wkv matrix up to 9 ms. Only at TP 1 without GTP sharding (no collective in any matrix's update); otherwise the order stays. No extra memory. | Yes, by test: each matrix's update reads and writes only its own state; parameters, FP32 masters, Muon and Sinkhorn momenta, Adam states and MXFP8 weights bit for bit (the tests of `MCORE_MUON_CLIP_FOLD`) |
| `MCORE_MUON_CLIP_FOLD` | off | `1` opts in | With `MCORE_MUON_FUSED_ELEMENTWISE`, the gradient clip no longer multiplies the Muon gradients in memory: `ChainedOptimizer.step` and `MegatronOptimizer.clip_grad_norm` hand the device clip coefficient (computed once, with the clip's own operations, by `clip_grads.clip_coefficient`) to the `TensorParallelMuon` optimizers under the clipped optimizer (nested chains included: the LayerWise optimizer inside the outer chain), per matrix, and the fused momentum pass multiplies each gradient in registers before both lerps with inline PTX `mul.rn.ftz.f32`, the instruction of TE's fast-math `multi_tensor_scale_tensor` (subnormal gradients flush to zero as before, also at a coefficient of 1); matrices that fall back to Emerging-Optimizers' step get TE's multiply on their gradient right before that step, and every other gradient of the clip (Sinkhorn shards, Adam, separate grad-norm groups) keeps TE's multiply in the clip. Removes the clip's read-and-write pass over a rank's 4.6-4.8 G Muon gradient elements (about 7 of the clip's 9.8 ms per step in an nsys profile of the 16-GPU proxy; the Sinkhorn shards' 1.5 G stay). Measured end to end together with `MCORE_MUON_STEP_REORDER`, with `MCORE_MUON_FUSED_ELEMENTWISE` on in both runs: 0.114 s less per step (14.45 instead of 14.57 s). In the replay of `MCORE_MUON_STEP_REORDER`: 4-6 ms per step alone and 6-10 ms with the reorder (7.7 ms for the slowest of four ranks in two runs) at the bench's host speed; with a slower host the fold alone gains nothing (its GPU time then hides behind host-bound time) and needs the reorder. Not folded (today's clip): with `--log-num-zeros-in-grad` (it counts the zeros of the clipped gradients), a finite `grad_norm_skip_threshold`, decoupled gradients, a host-float norm, and optimizers other than an exact `TensorParallelMuon` with the fused step. After the step the gradient buffers hold the unclipped Muon gradients; nothing reads them before the next `zero_grad_buffer` or the MXFP8 parameter gather that overwrites them. No extra memory. | Yes, by test: parameters, FP32 masters, Muon and Sinkhorn momenta, Adam states and MXFP8 weights bit for bit over several steps, clip active and clamped to 1 with subnormal gradients, fused and fallback matrices, nested chains, the LayerWise optimizer on four ranks (dense and expert-DP 2, Sinkhorn embeddings, graphed forward-backward); the in-register multiply equals TE's over every FP32 pattern around the subnormal boundary |
| `MCORE_CSA2_REINDEX_CHUNK_ROWS` | unset (128 rows) | positive integer opts in, e.g. `1024` | The Reindex layers' selection runs in chunks of N query rows (the value) instead of 128. Each chunk launches the candidate scorer, cuDNN's radix Top-K, the compaction and the index map once, and 128 rows leave the last three latency-bound (fewer CTAs than SMs): at 64K and CP16 a call is 32 chunks, 4,096 launches of each kernel per step. A chunk holds FP32 scores and the radix's int32 scratch, 12 B per candidate key and row, within N x 256 KiB; wider candidate sets get fewer rows, so `128` chunks like the default at every width. Measured on one GB300 at the proxy shape (4096 rows, 16,384 candidate keys, MXFP8, Top-K 512), one call replayed in a CUDA graph: 4.92 ms with 128 rows, 4.46 ms with 512, 4.38 ms with 1024 on the last CP rank (4.03, 3.60 and 3.55 ms on the first), for 73 or 170 MiB more transient memory per call (57 MiB with 128 rows). Measured end to end with `1024`: 0.083 s less per step (14.54 instead of 14.62 s). | Yes, by test: rows are scored and ranked independently, and the compaction keeps the radix's exact winners with ties broken by column, also when cuDNN switches to its large-occupancy radix (above 148 rows) |
| `MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE` | off | `1` opts in | With MXFP8 primary weights (`--fp8-param-gather`), TE swizzles a weight's scales into the GEMM layout inside every GEMM that reads it: the row-wise scales before each forward GEMM and the column-wise scales before each dgrad GEMM, twice per weight and microbatch. With the switch, the TE `Linear` and `LayerNormLinear` wrappers swizzle both directions once per step, on the first microbatch (after the updated weight is re-quantized, in the optimizer step or the forward pre-hook), into persistent buffers that the GEMMs then read; the weight keeps its compact scales. Only training forwards (training mode, gradients enabled) use the cache; evaluation and inference forwards read the weight as before. On the 16-GPU proxy (32 microbatches) the per-GEMM swizzles take about 73 ms per step. Measured end to end: 0.071 s less per step (14.55 instead of 14.62 s). Costs a second copy of the scales (about 3% of the MXFP8 weight bytes) and one device copy per weight and direction per step. Works eagerly and with `--cuda-graph-impl full_iteration` (the graph captures the refresh); it is ignored with per-layer graphs (`local`, `transformer_engine`). | Yes: the same swizzle kernel on the same scales, made once instead of per GEMM |
| `MCORE_OUTPUT_ROPE_O_INPLACE` | off | `1` opts in | The CSA attention Functions rotate their output (the output RoPE of DSv4 attention) in place and save it for backward, and the backward un-rotated the saved output into a fresh copy for the attention kernels (256 MiB per layer and microbatch on the 64K proxy: 4,096 rows of 64 heads of 512 BF16 values). With the switch it un-rotates the saved output in place, rewriting only the 64 rotary columns of each head with the same Triton kernel, where the output's producer guarantees that nothing reads the rotated output after the attention backward starts (`OutputRopeParams.backward_may_overwrite_output`: the grouped output projection's own GEMMs, whose backward runs first; not TE `BatchedLinear` or offloaded core attention, which keep the copy and log it once). The in-place undo bumps the saved output's autograd version, so a second backward through the graph raises instead of reading un-rotated values. The first reconstruction for each shape and dtype stays out of place: Triton autotunes on it, and the in-place launches then reuse its launch configuration. Measured end to end: 0.069 s less per step (14.50 instead of 14.57 s); peak memory unchanged. | Yes, by test: the same kernel code and launch configuration on the same values, the NoPE columns left as they are; the attention Functions' outputs, kernel inputs and gradients match bit for bit with stand-in kernels and with FlashMLA and cuDNN's deterministic backward |
| `MCORE_OUTPUT_ROPE_DO_INPLACE` | off | `1` opts in | The same for the output gradient: the CSA attention backward un-rotates the incoming gradient of the attention output in its own buffer (as NVIDIA/Megatron-LM#7036 does) instead of copying all of it into a fresh buffer (256 MiB per layer and microbatch on the 64K proxy). The gradient is the fresh input gradient of the grouped output projection, which nothing else reads; a non-contiguous gradient is still copied first. The first launch for each shape and dtype stays out of place, as above. Measured end to end: 0.053 s less per step (14.57 instead of 14.62 s). | Yes, by test: the same kernel code and launch configuration on the same values; outputs, kernel inputs and gradients match bit for bit with stand-in kernels and with FlashMLA and cuDNN's deterministic backward |
| `MCORE_DSV4_WQB_WGRAD_OVERLAP` | off | `1` opts in | The TE query up-projection of DSv4 attention (wq_b, 1280 -> 32768 features) runs its wgrad GEMM on a side stream next to its dgrad GEMM: its backward forks a side stream just before the dgrad and joins it right after the wgrad, so the wgrad's tiles fill the SMs that the dgrad's last wave leaves idle. At 4096 tokens per rank the MXFP8 dgrad (M=4096, N=1280, K=32768) is 320 output tiles of 128x128, 2.1 waves on a GB300's 152 SMs, and cuBLASLt has nothing faster for it (its split-K algorithms are 10-60% slower; the wgrads' default algorithms are also the fastest of their heuristic candidates). Measured on one GB300 at the proxy shape, forward and backward of 4 microbatches in one CUDA graph with `MCORE_MXFP8_WEIGHT_SWIZZLE_CACHE`: 46.5 us less per layer and microbatch (503.5 -> 457.0 us); 12.9 us without the swizzle cache, whose per-GEMM scale swizzle then starts the wgrad ahead of the dgrad. Costs a second cuBLAS workspace (32 MiB) for the side stream. Measured end to end: 0.017 s less per step (14.60 instead of 14.62 s). Works eagerly and with `--cuda-graph-impl full_iteration` (the fork and join are event waits); with `delay_wgrad_compute`, batch-invariant mode or without fused `main_grad` accumulation the wgrad keeps its place. | Yes, by test: the same TE kernels on the same inputs; outputs, input gradients and `main_grad` match bit for bit, eagerly, in a CUDA graph and in Muon/MXFP8 DDP trajectories |
| `MCORE_DSV4_WQA_DGRAD_ACCUMULATE` | off | `1` opts in | The input of every DSv4 attention layer (the normalized hidden states, 4096 x 5120 per CP rank) is read by the Q down-projection (wq_a) and by the KV projection (and, in Full layers, the CSA compressor), and autograd added wq_a's input gradient (its MXFP8 dgrad GEMM) to the other readers' gradient sum in a separate 4096 x 5120 BF16 add: 20.6 us per layer and microbatch on the main stream, 26.4 / 26.7 ms per step on CP rank 15 / 0 in an nsys profile of the 16-GPU proxy (1,280 adds, nothing else running meanwhile). With the switch the other readers read the hidden states through an autograd node (`te_dgrad_accumulate.route_input_gradient`) that hands their gradient sum, summed by autograd as before, to wq_a's backward, and a wrapper of TE's `general_gemm` (scoped to wq_a's autograd node by pre/post hooks, as `MCORE_DSV4_WQB_WGRAD_OVERLAP`'s) passes that sum to the dgrad GEMM as its output with `accumulate=True` (cuBLASLt beta = 1). The node also orders wq_a's backward after the other readers', as autograd ran it anyway (wq_a reads the input first in forward); the CP halo exchange's gradient is added afterwards, as before. When the GEMM cannot take the sum (another GEMM configuration) the hook adds it, and a sum that is not a dense contiguous tensor of the input's shape goes back to autograd; both with the same result. Measured on one GB300 node (CP4 at the proxy's 4,096 rows per rank, an 8-layer stack of whole V4.1 attention layers with the measured config's attention switches, forward and backward replayed in one CUDA graph, A/A controls within 0.8 us): 13.8-17.4 us less per layer and microbatch in three runs (one 19 us BF16 add fewer per layer, while the accumulating GEMM, which reads the sum, takes 2.4 us more than the plain dgrad). Measured end to end: 0.015 s less per step (14.72 instead of 14.73 s). Saves the 42 MB dgrad buffer per layer backward (transient), adds nothing. Works with `MCORE_DSV4_CP_HALO_ASYNC`, `MCORE_DSV4_CP_HALO_KV_BUFFER`, `MCORE_DSV4_WQB_WGRAD_OVERLAP` (whose `general_gemm` wrapper it stacks with), `mla_up_proj` recompute and the cuDNN norms (as the launcher sets them), eagerly and with `--cuda-graph-impl full_iteration`; without a TE `Linear` wq_a or outside autograd it does nothing, and a column-parallel Linear (TP > 1 or sequence parallel, which reduces its dgrad after the GEMM) is left unchanged. | Yes, by test: cuBLASLt rounds the FP32 product to BF16 before adding the given output, so the GEMM gives the plain dgrad followed by the BF16 add bit for bit (checked on GB300 for MXFP8, MXFP8 primary weights and BF16 at the proxy's and the tests' shapes, -0.0 and +0.0 in the sum, into a row view of the KV dgrad); outputs, indexer losses and all gradients, main_grad included, of V4.1 attention stacks (CP 1, 2 and 4, MXFP8 and BF16, with the switches above off and on) match bit for bit, eagerly and replayed from one CUDA graph |
| `MCORE_FULL_CG_PREFETCH_BATCH` | off | `1` opts in | With `--cuda-graph-impl full_iteration`, reads the next step's microbatches from the data loader as soon as the training graph launch returns, while the GPU still runs the replay (the launch returns about 3 s before the end of a 14.8 s step on the 64K proxy), instead of after the eager optimizer step, while the GPU idles. The next step takes them in order and records them in the `RerunDataIterator` replay buffer as its own reads would; data-loader errors and the end of the data surface where the step reads them. With the sequence-packing scheduler at data-parallel size 1 (no TP, PP or VPP), every rank loads the whole global batch, so scheduling and packing need no collective (the reroute's all-to-alls only move each rank's own samples): they run then too, on the host, and the packed microbatches are copied to the device on a side stream, so no kernel runs next to the graph and nothing waits for it; the next step waits for those copies and copies the microbatches into the graph inputs. With a model input hook (`forward_step.prepare_full_graph_inputs`, which V4.1 sets for the symmetric Engram full graph), that hook still reads the step's (packed) microbatches, checks their signatures, copies them into the static inputs and binds the Engram hash sources outside the graph, and the graph still rewrites those sources in place from the static tokens: the prefetch only fills new tensors that no graph reads, and the static inputs change only in the next step's hook, after the replay that reads them. In an nsys profile of the 16-GPU proxy, 98-112 ms pass on the 8 traced ranks between the end of the optimizer and the graph launch (85-98 ms of GPU idle): 52-62 ms of data-loader reads (8 workers hold 16 of the 32 microbatches ready), 37-47 ms of scheduling and packing (167 host syncs, 6 all-to-alls over the CP16 group), 4 ms of copies into the graph inputs, besides the 10 ms gradient-buffer zeroing. On one GB300 node (the real `train_step`, data loader with 8 workers and MockVarlenDataset at 64K tokens, 32 microbatches, a 2 s stand-in graph) the GPU gap before the graph launch drops from 79-105 ms to 3-4 ms with DP1-CP4 (steps 87-93 ms shorter) and from 98-107 ms to 20-22 ms with DP4, where only the reads move (scheduling keeps its collectives); the prefetch takes 76-100 ms of host time under the replay, also with `CUDA_DEVICE_MAX_CONNECTIONS=1`. Measured end to end: 0.096 s less per step (14.50 instead of 14.60 s). Costs one step's raw microbatches in pinned host memory for one more step and, packing ahead, the packed global batch on the device until the end of the next step and its pinned staging copy (56 MB each per rank on the proxy). Without the full-iteration graph, or with a data-loader state saved with the checkpoints (`dataloader_save`, which would count the prefetched microbatches as read), the switch has no effect. If packing ahead fails on a rank (for example out of memory in a pinned or device copy), the run stops with an error instead of packing that step on that rank alone, in collectives that the ranks which packed ahead would not join. | Yes, by test: the same microbatches in the same order, scheduled and packed by the same functions; losses, gradient norms, graph inputs, rerun buffers and parameters of `train_step` trajectories (eager warmup, capture, replays, 8 loader workers; DP1, DP4 and DP1-CP4, packed and unpacked, and with a model input hook) match bit for bit |
| `MCORE_COMPONENT_NVTX` | off | `1` opts in | NVTX ranges per model component (`comp:<name>`) and layer (`layer:<n>`), forward and backward, also recorded during CUDA-graph capture. | Yes: host-only |

"By test" means the equality was checked on GB300 rather than following from the code: re-run
the determinism tests under `tests/unit_tests/determinism/kernels/` after a cuDNN Frontend or
cuBLAS upgrade and on other GPUs. Other changes in the same work need no switch and are
bit-identical too: the V4.1 state codec reuses the packed layouts after attention graph replays
and restores the chunk-start state once per forward, packed THD batches are built with fewer
host syncs, `pretrain_hybrid.get_batch` builds its transformer config once per argument
namespace, and the Engram JSON is parsed once per path. Full-iteration CUDA graphs can also
capture V4.1 training now (`--cuda-graph-impl full_iteration`). With Engram they require
`"communication_backend": "static"` or the fixed-input symmetric schedule described above,
and at least one warmup step. NCCL and HybridEP still plan their EP lookups on the host,
so those combinations are rejected.

The numbers above also use these run settings, outside Megatron-LM's switches:

```text
--moe-megakernel-backend mok
--moe-megakernel-backend-config '{"fwd_num_comm_sms": 34, "bwd_num_comm_sms": 34, "minibatch_size": 8192, "macrobatch_size": 32768, "schedule_capacity_multiplier": 0.0625, "all_gather_top_experts_chunk_bytes": 2048}'
--recompute-granularity selective --recompute-modules mhc --mhc-recompute-layer-num 2
```

The backend config replaces MoK's whole configuration, so keys left out take MoK's defaults (for
example a `schedule_capacity_multiplier` of 0.5); give all six. The baseline ran 28/28
communication SMs and minibatch 4096 with the same other values. MoK is built from its PR #7
(commit `ad5e5b4`) with per-call host-overhead trims on top; both live in the MoK repository,
and `MCORE_MOK_SKIP_UNROUTED_GRAD_MASK` needs at least that build. Recomputing only `mhc`
instead of the baseline's `mla_up_proj mhc` trades activation memory for time; recomputation
reruns the same kernels on the same inputs, so values are expected to match. The measured runs
also set `MCORE_CSA2_PAD_ROW_CAPACITY=32`: the proxy data has at most one padding row per
microbatch. The MoK build and its schedule options are outside Megatron-LM's bit-identity tests:
keep them fixed when comparing switch settings, and keep `MCORE_CSA2_CUDNN_INDEXER_LOSS`,
`MCORE_MHC_SP_CUTILE_PROJ_RMS`, `MCORE_ENGRAM_FUSED_GATE` and `MCORE_SINKHORN_FUSED` off when the
comparison must be bit-identical.
