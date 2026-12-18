# Offline KD V3: Paired Inputs and Targets

V3 stores the teacher's processed training inputs beside its sparse log probabilities.
The student replaces its training dataloader with cache replay. It needs the tokenizer
and model configuration, but does not need the original training dataset or a matching
dataset seed. Teachers always write V3. Students read V3 by default; set
`--logits-load-format 2` (`student_load.format = 2`) to read an existing V1 or V2 cache
through the [legacy path](offline_logits_distillation.md), which detects V1 itself.

See [Storage](#storage) for the directory layouts, Arrow columns, JSON sidecar fields,
and metadata contract. The [student corpus manifest](#student-corpus-manifest) is a
separate, in-memory loading plan.

## Native Python recipes

V3 is supported by `examples/bridge/recipes/run_recipe.py` and
`megatron.training.api.pretrain` with native configs; no CLI namespace is needed.
Start with the runnable `offline_kd_recipes.py` example in the
[V1/V2 guide](offline_logits_distillation.md#native-python-recipe-launch), then add:

```python
def teacher_v3():
    cfg = _base("/tmp/offline-kd/v3-teacher-progress")
    cfg.train.freeze_all_layers = True
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(
            directory="/tmp/offline-kd/v3", top_k=32
        )
    )
    return cfg


def student_v3():
    cfg = _base("/tmp/offline-kd/v3-student-progress")
    cfg.data.dataset = None
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/tmp/offline-kd/v3")
    )
    return cfg
```

```sh
uv run python -m torch.distributed.run --nproc_per_node=1 examples/bridge/recipes/run_recipe.py \
    --recipe offline_kd_recipes:teacher_v3
uv run python -m torch.distributed.run --nproc_per_node=1 examples/bridge/recipes/run_recipe.py \
    --recipe offline_kd_recipes:student_v3
```

The student needs the matching tokenizer and an explicit execution width in
`cfg.model.transformer.max_seq_length_per_sample` (128 in `_base`).
`cfg.model.seq_length` is the model's positional capacity, which may be larger;
it is not the requested replay width. CP requires an execution width divisible by
`2 * context_parallel_size`. The validated cache contract supplies the training
attention/packed layout automatically, including SFT segments; no dummy SFT dataset
or layout flag is required. With `cfg.data.dataset = None`, no original training
dataset is constructed. To retain ordinary LM validation, keep a dataset configured
for validation; its layout and loss remain independent of replay training.
Validation rows may be shorter than the replay execution width; they must still fit
within that width and the model's position capacity. An SFT validation dataset uses
its own `sequence_length` as its pack width.

For corpus production, also set `corpus_source`:

```python
def teacher_corpus():
    cfg = teacher_v3()
    cfg.offline_distillation.teacher_save = LogitsSaveConfig(
        directory="/tmp/offline-kd/corpus", corpus_source="source", top_k=32
    )
    # For a real source, supply exactly one unweighted prefix (or SFT file).
    cfg.data.dataset.blend = (["/datasets/source"], None)
    cfg.checkpoint.save = "/tmp/offline-kd/corpus-progress/source"
    return cfg


def student_corpus():
    cfg = student_v3()
    cfg.offline_distillation.student_load = LogitsLoadConfig(
        corpus_blend="/datasets/student-blend.json"
    )
    return cfg
```

The teacher writes under `directory/corpus_source`; the declared `directory`
remains the corpus root. Native finalization selects the
whole source (`split="100,0,0"`), and replaces the requested iteration budget with
one epoch after dataset construction. Omit `train_samples`, disable validation
(`cfg.validation.eval_iters = 0`), use the sequential loader, and keep the teacher
frozen with a fixed global batch size. These constraints are validated for native
recipes as well as CLI launches.

For the student, the [blend JSON](#training-on-a-corpus-blend) supplies the corpus
root when `directory` is omitted, and `corpus_blend` enables paired loading
automatically. The student's own `train_iters` or `train_samples` sets its budget;
it may use fewer samples than the teacher saved. Corpus shuffle ordering is selected
by the blend's seed; `shuffle_shards` is reserved for replay caches.

## Dumping

Add these flags to a normal `pretrain_gpt.py` or `pretrain_hybrid.py` teacher launch:

```sh
--logits-save-dir /data/teacher-v3 \
--logits-save-top-k 128 \
--logits-save-dtype fp16 \
--freeze-all-layers \
--async-save --use-persistent-ckpt-worker \
--save /data/teacher-progress --save-interval 100
```

`--logits-save-dtype` is `fp16` or `fp32`; V3 files do not store `bf16` targets.
The teacher still uses its original dataset flags. `--freeze-all-layers` is optional;
omit it only when intentionally collecting targets while training the teacher.
`--save` and `--save-interval` are required: the save interval is the flush interval,
and each flush writes one data part per teacher DP rank followed by one flush index.
Teacher batch-size ramp-up, `--iterations-to-skip` (including iterations added from
`--result-rejected-tracker-filename`), and `--allow-ambiguous-pad-tokens` are rejected.
A frozen teacher must score deterministically: it still runs in train mode, so set
`--hidden-dropout 0 --attention-dropout 0` (both default to 0.1); MoE input jitter and
token dropping (`--moe-expert-capacity-factor`, `--moe-token-dropping`) are rejected too.

The teacher buffers each accepted iteration in POSIX shared memory (`/dev/shm`).
At a flush it sends only segment names, lengths and the shared schema to the existing
async checkpoint worker. That worker compresses the data into a node-local temporary
Arrow file, releasing each input segment as it goes, uploads or copies the completed
file to the destination, and removes the temporary file after success. No extra writer
process is started, and no full-flush payload is pickled through the worker queue.

The worker handles one flush at a time. While it uploads one flush, at most two later
flushes wait in shared memory; past that, the teacher waits for the worker. This lets
uploads fall behind by up to two save intervals before training slows.
Each writer may also use at most its share of 80% of the node's free `/dev/shm`, split
evenly among the node's writers. One writer runs per tensor- and context-parallel
group on the last pipeline stage. One complete save interval must fit that share;
otherwise shorten `--save-interval` or give the job more shared memory. Shared memory
counts against the job's host RAM limit. If the async checkpoint worker exits, the
teacher stops with an error instead of waiting. Upload failures retain the local file
and do not publish the flush or advance its tracker.

A dump job resumes like a Megatron checkpoint: it starts at `--override-ckpt-iteration`
if given, else at the iteration in its `--save` progress tracker, else at zero (a training
teacher resumes from its weight checkpoints as usual). Everything already published from
that iteration to the job's end (the next multiple of `--exit-interval`, or
`--train-iters`) is unpublished at startup and rewritten, so an override or an edited
tracker redoes the data from that point. The tracker advances only after every writer's
upload of a flush has succeeded, so a failed or interrupted flush is rewritten when the
job is resubmitted. A start or end inside a published flush is rejected.

Each raw CPU microbatch is captured before TP field filtering, packed flattening, or
CP partitioning. An explicit token mapping gathers CP outputs back into sample order.
The saver checks that every unmasked token has a target. Rerun attempts remain
provisional until the training loop accepts an attempt.

### Parallel dump jobs

Several frozen teacher jobs can dump disjoint iteration ranges of one cache at the same
time. Give every job the same `--train-iters` (so the dataset order is identical) and the
same `--exit-interval E`, and start job `k` with `--override-ckpt-iteration k*E`:

```sh
# job 0: iterations [0, 10000)
--train-iters 50000 --exit-interval 10000 --override-ckpt-iteration 0
# job 1: iterations [10000, 20000)
--train-iters 50000 --exit-interval 10000 --override-ckpt-iteration 10000
```

Megatron exits at the next multiple of `E`, so each job owns
`[start, next multiple of E)`. `--exit-interval` and `--override-ckpt-iteration` must
be multiples of `--save-interval`, so every job's flushes line up with a single
sequential dump. Give each job its own `--save` directory.

As for Megatron checkpoints, the override always wins: resubmitting a job with its
override still in the script rewrites its whole range. To continue a preempted job where
it stopped, pass the override only on its first launch, for example
`[ -f "$SAVE/latest_checkpointed_iteration.txt" ] || OVERRIDE="--override-ckpt-iteration $((k*E))"`;
its tracker then supplies the start. Do not resubmit a finished job without its override:
its tracker points at the next job's range, which it would rewrite. A single sequential
writer needs no override, and `--exit-interval` keeps its usual periodic meaning (for
example, to requeue every N iterations).

Every file records the cache settings (see [Metadata](#metadata)). A teacher checks them
against an existing file at startup, and students check every file before using its data:
a file whose required settings differ is rejected, and differences in recorded settings
(teacher, data, split, seed, sample budget, ...) are reported by name but don't block.
Corpus sources additionally enforce the sample-order invariants described below.

### Corpus dumps

A corpus dump scores one whole source dataset into its own folder, so that dumps of
several sources can later be blended like ordinary dataset files instead of replayed as
one run. A corpus source is generic, like the files it comes from: complete, unweighted
and unsplit. Weights, repetition and train/validation choices belong to blends. A frozen
teacher scores one unweighted `--data-path` prefix (or SFT file) exactly once, using
Megatron's GPT windows or SFT rows at the teacher's `--seq-length`. The dump ignores
`--split` and preserves the underlying dataset's order:

```sh
for source in web_crawl math_sft code; do
  torchrun ... pretrain_gpt.py <frozen teacher args> --eval-iters 0 \
    --data-path "$DATA/$source" --logits-save-corpus-source "$source" \
    --logits-save-dir "$CORPUS" --logits-save-top-k 128 \
    --save "$PROGRESS/$source" --save-interval 100
done
```

Each job writes `<corpus>/<source>/` and sizes itself to the source, ignoring
`--train-iters`. Jobs for
different sources can run in parallel, and each source can itself be split into parallel
range jobs as above. Sources of one corpus must share a tokenizer (a job refuses to start
otherwise); a different teacher is reported, not refused. Corpus production requires
Megatron's sequential sampler (`--dataloader-type single`, the default), because filler
samples are recognized by their position, and a fixed global batch size, which must also
stay unchanged on resume. DP size, microbatch size and the flush interval may change
between jobs of one source; student DP and batch sizes are independent of all of them.

The epoch is padded to a whole number of global batches by repeating its first samples;
the source's epoch size is recorded as the required `num_samples` setting. The saver
removes filler samples and their targets before serialization. A source is complete
when the published chunks contain exactly `num_samples` real rows. Megatron's own dataset builder decides
the samples, so SFT truncation and pretraining windows are exactly as in training.
The writer first builds the ordinary GPT/SFT dataset and then applies the one-epoch
padding wrapper. The dump seed still controls underlying dataset construction, which
may shuffle samples itself; the wrapper adds no permutation or O(N) shuffle index.
Student blend ordering has its own seed.

#### Corpus resume and replacement

Corpus jobs resume and redo exactly like replay dumps: a job starts at
`--override-ckpt-iteration`, else at its `--save` tracker, else at zero, and unpublishes
every chunk that starts within its range before regenerating it. The tracker is a teacher
iteration, not a stored-row offset: `128` means keep the chunks before iteration 128 and
rewrite from there. An interruption after a chunk's index is published but before the
tracker advances regenerates that chunk on restart. A start or end inside a chunk is
rejected.

Chunks the job keeps must match its settings and global batch size; chunks it rewrites
need not, so a rewrite of the whole source may change them. These checks run before any
index is removed. Every parallel range job needs its own `--save` directory, and
concurrent writers to the same range are unsupported.

Consumers cache an immutable snapshot. Stop affected students and rebuild their
loading plans before replacing corpus files. A previously trained student's manifest
hash may reject the replacement; restarting a reader does not authorize changing its
checkpoint's pinned schedule. Use another corpus directory if old readers must continue.

## Loading

Add these flags to a student launch, with ordinary student model/checkpoint arguments:

```sh
--logits-load-dir /data/teacher-v3 \
--logits-load-kd-loss-alpha 1.0 \
--dataloader-type single \
--eval-iters 0
```

Do not provide a training data source just to align the targets. Set `--train-samples`
or `--train-iters` to the desired student budget. Sequential replay consumes each saved
sample once. Shuffled replay and corpus blends can repeat samples as described below.
The available cache must cover the complete final student global batch. If validation
is enabled, provide an explicit ordinary validation dataset (or mock data).
Validation uses LM loss without cached KD
targets, and does not build the original training split.

Use the same tokenizer as the teacher (checked by fingerprint, see
[Tokenizer fingerprint](#tokenizer-fingerprint)) and settings that reproduce the cache's
`attention_mode`. The student's padded vocabulary must be at least its tokenizer's size
(identical to the teacher's once the fingerprints match); it need not equal the teacher's.
Stored targets never point at vocabulary padding (see [Target contract](#target-contract)),
so every target is representable by the student. Stored labels, loss weights and positions are replayed exactly.
The teacher's dataset settings are recorded rather than checked against the student;
`--logits-load-ignore-hash` is unnecessary for V3. Readers check file sizes, schemas and
input/target row alignment. V3 does not store content checksums or recompute hashes of
the original dataset; `--logits-load-ignore-errors` is rejected.

### Training on a corpus blend

A student trains on a blend of corpus sources (see [Corpus dumps](#corpus-dumps)) with
`--logits-load-corpus-blend blend.json` instead of `--logits-load-dir`:

```json
{"corpus": "/data/corpus", "sources": {"web_crawl": 0.7, "math_sft": 0.3},
 "seed": 1234, "lanes": 64}
```

Weights are in samples, as in Megatron's `BlendedDataset`. At startup, world rank 0
plans the schedule for the training budget (`--train-samples`, or `--train-iters` times
the global batch size) and logs each source's realized share of samples and of supervised
tokens:

- Each source contributes whole seeded passes over its blocks, then a seeded subset.
  An allocation larger than the source's epoch repeats it; a smaller allocation selects
  a subset. Weights are relative proportions, not epoch counts. Fillers are never
  stored, and a source whose dump is not finished is refused.
- Every source is spread evenly along one stream, and the stream is cut into `lanes`
  equal lanes. Global sample `p` is position `p // lanes` of lane `p % lanes`, so the
  schedule does not depend on the student's DP size, and every global batch draws from
  up to `lanes` places in the stream.
- When `lanes` is a multiple of DP × microbatch size, each lane is read by exactly one
  student rank, one ranged read per block. Otherwise ranks share lanes and read the same
  blocks. Each rank keeps about `lanes / DP × --logits-load-msc-prefetch-depth` blocks
  (32 MiB uncompressed each) in flight.

Weights affect the student's consumption only. Every real sample is dumped once,
regardless of any later blend; the saver excludes final-batch fillers before writing.
The manifest does not store another `weight` field per source: requested weights remain
in its copy of the blend configuration.

The sources must share tokenizer identity, attention mode, prefix stability and features. Their
top-K widths may differ: collation pads K to the batch maximum with masked entries. Teacher identity is recorded per source. The checkpoint pins the plan's hash: a resume re-plans and refuses a different
file table or sample schedule, but accepts a changed budget that rounds to the same lanes. Changing DP or microbatch size on resume is fine.
Shuffling flags do not apply. Validation works as with replay, from `--data-path` with
LM loss only; to hold data out of a blend, dump it as its own source and leave it out.

Outside Megatron, `format/blend.py` plans the same schedule (`plan`, then `rank_plan` per
data-parallel rank). A Hugging Face consumer is provided by ModelOpt rather than Megatron.
Stored labels are already shifted to line up with the logits at the same position.

### Reordering, subsets, and growing dumps

Enable deterministic shard-group reordering with:

```sh
--logits-load-shuffle-shards 123
```

Omitting this option keeps sequential loading; `--logits-load-shuffle-shards 0` enables
shuffling with seed zero. The shuffle seed is independent of the teacher dataset seed.
One reorder unit is one flush (all teacher DP parts for it). Samples inside a flush keep
their replay order (see [Batch and parallelism changes](#batch-and-parallelism-changes)). A smaller student budget consumes a prefix of the
selected order, and may stop within a flush at a student iteration boundary. It does not
require the teacher's global batch size.

Shuffling uses the groups published when the student first starts; that extent is saved
with the student checkpoint and reused on resume, even if the teacher keeps publishing.
Whether a dump is finished before shuffling it is up to you.

With shuffling, a student budget (`--train-samples`, or `--train-iters` times the global
batch size) larger than the shuffled extent replays it in whole passes, each group once per
pass and each pass in a fresh order from the same seed (the first pass is the order a
smaller budget would see). Raising the budget on resume only appends passes. Sequential
loading never repeats: it reads a possibly growing dump and fails when the student runs
past what is published.

Sequential loading can read a teacher dump that is still growing without extra flags.
When the next student iteration would cross the known published prefix, world rank 0
lists the cache once and shares any newly published groups with every rank. If there are
still too few samples, all ranks raise the same exhaustion error; replay does not sleep
or poll. Start the student after the teacher has published enough data to stay ahead of
consumption. A flush is published once its `index.json` exists, which happens only
after every teacher DP rank's part has been uploaded. Replay never crosses a hole in the published prefix; when later ranges
are already published (for example, parallel dump jobs that are still writing), it logs
a warning naming the gap, and only fails if the student actually needs those samples.

### Batch and parallelism changes

Students may change DP, microbatch size, global batch size, and use batch-size ramp-up.
Replay derives the next iteration's consumption from Megatron's current microbatch
calculator.

Each student DP rank reads one contiguous slice of every global batch, and within a
teacher iteration replay orders samples writer by writer (all of teacher DP rank 0's
rows, then rank 1's, ...). With the teacher's global batch size, a student global batch
holds exactly the teacher's samples (only their order differs, which does not change
the gradient), and each student rank reads its own parts:

- student DP dividing teacher DP: each rank streams whole parts no other rank reads
  (student rank `r` of `D` reads teacher ranks `r*W/D` to `(r+1)*W/D - 1`);
- student DP a multiple of teacher DP: each rank reads its own contiguous rows of one
  part; ranks share only blocks that straddle their row boundaries.

Each rank keeps one stream per teacher part it reads, decoding a bounded window of blocks
ahead, and the stream continues across flush boundaries without a cold start.

When the student DP size does not divide the teacher's, or the student microbatch is
smaller than the teacher's, several student ranks read the same teacher block, so the
bytes read exceed the dump size by that factor (as in V2).

Dumps store no padding (see [Stored records](#stored-records)); the student lays each
sample out again for its own configuration. Only CP rank 0 of each data-parallel replica
reads storage; it maps targets for every CP rank and scatters them.

Lengths are checked per sample, not against the producer's recorded `seq_length` or
`padding_divisor`:

- Non-packed samples pad their tail to the student sequence length. A longer sample
  keeps its prefix (prefix shortening), which requires a `prefix_stable` cache (see
  [Metadata](#metadata)); otherwise it is an error naming the sample. A sample whose
  supervised tokens all lie beyond the student length trains on nothing; the first one
  is reported and the rest are counted.
- Packed samples (`isolated_segments`) pad each segment to the student's own SFT divisor
  (`2·CP` when CP > 1, times TP with sequence parallelism) and extend the last segment to
  the student sequence length, as Megatron SFT does. A pack that no longer fits is an
  error naming the sample, except a single segment, which is prefix-shortened like a
  non-packed sample.

Replay cannot recover tokens discarded by the teacher's dataset builder. Changing TP or PP
also requires a compatible model checkpoint and Megatron configuration.

## Storage

Local paths and configured `msc://` storage are supported; remote paths require
`--enable-msc`.

### Directory layouts

Both dump modes write one directory per flush, named by its teacher iteration range
`<kind>-<start>-<end>` (12-digit iterations, exclusive end): `replay-...` for replay
caches and `chunk-...` for corpus sources. Each holds one `part-<rank>.arrow` per
teacher DP rank, and an `index.json` written only after every part has been uploaded.
The prefix tells the two modes apart, and a missing or corrupt part names the DP rank
(and so the node) that wrote it. There are no per-part index sidecars.

```text
/data/teacher-v3/                     # replay cache: teacher --logits-save-dir
├── replay-000000000000-000000000100/
│   ├── part-000000.arrow             # teacher DP rank 0
│   ├── part-000001.arrow
│   └── index.json                    # published last
└── replay-000000000100-000000000200/
    ├── part-000000.arrow
    └── index.json                    # this flush ran with teacher DP 1
```

Each replay index lists one part per writer and records its own `writer_mbs`, so
teacher DP and microbatch size may change between dump jobs; the global batch size may not.

A corpus root contains independent chunks per source. The source directory name comes
from `--logits-save-corpus-source`, and the student blend configuration refers to that name:

```text
/data/corpus/                         # teacher --logits-save-dir; blend "corpus"
├── web_crawl/                        # --logits-save-corpus-source web_crawl
│   ├── chunk-000000000000-000000000128/
│   │   ├── part-000000.arrow
│   │   ├── part-000001.arrow
│   │   └── index.json
│   ├── chunk-000000000128-000000000256/
│   │   ├── part-000000.arrow
│   │   └── index.json
│   └── ...
└── math_sft/                         # --logits-save-corpus-source math_sft
    ├── chunk-000000000000-000000000128/
    │   ├── part-000000.arrow
    │   └── index.json
    └── ...

/data/student-blend.json              # user-authored configuration, outside the dump
/data/teacher-progress/<job>/         # frozen teacher's progress tracker from --save
/data/student-progress/               # normal student checkpoints from --save
```

As for replay, Megatron names a chunk by its teacher iterations and a part by the
writer's DP rank. A final writer with no real rows creates no part. Consumers follow the
explicit part paths in the chunk index, so other producers may name their chunks and
parts differently.

Each source has its own epoch size. Teacher progress is separate from the Arrow dump:
each parallel dump job needs its own progress directory, containing the tracker rather
than copies of the frozen weights.
The student blend JSON is an input configuration, not an automatically generated dump
file. V3 creates no separate input/target files, `metadata.json`, completion marker, or
student planning artifact inside the dump; the student plans in memory at startup and
writes no plan files anywhere. Required settings are embedded in every Arrow file's
schema metadata and stored once in its flush or chunk index.

Corpus parts have no individual `.index.json` sidecars and there is no `commit.json`.
The chunk's `index.json` consolidates all part indexes and publishes the entire chunk.

### Arrow files and publication

A data file is an [Arrow IPC file](https://arrow.apache.org/docs/format/Columnar.html#ipc-file-format)
with zstd-compressed buffers: one row per sample, the input columns first and then the
target columns, grouped into record batches ("blocks") of at most 32 MiB uncompressed
(a larger sample gets a block of its own). PyArrow opens the file directly; V3 adapters
interpret its sample columns and the settings in schema metadata under `offline_kd`.

Every writer returns its uploaded part's index in a flush-finalizer report. Once all
writers succeed, one rank publishes the flush's `index.json`, then advances the tracker.
Unindexed parts remain invisible. Final partial flushes use the same ordering
synchronously; redo removes affected indexes before overwriting data.

Replay index fields are `group_version` (currently 1), `start_iteration`,
`end_iteration`, `writer_mbs`, `settings`, `schemas` and `parts`. `parts` lists one
part per teacher DP writer in writer order; part `w` has `path` `part-<w>.arrow`
(relative to the flush directory) and the part fields below, and holds its expected row
count. Discovery lists only flush indexes and detects gaps and overlaps. A cache miss
fetches one flush index without per-part GETs or HEADs. A small bounded cache keeps the
flush being consumed while streams prefetch later ones.

Corpus planning lists once per source and reads each chunk index once, retaining one
chunk's JSON at a time. It keeps compact numeric block rows and one Arrow schema per
distinct column layout (see
[Student corpus manifest](#student-corpus-manifest)). Readers use the plan without
additional S3 index GETs, HEADs, or globs. A producer keeps its own source's chunk
indexes in memory for resume checks, and performs one sibling-source listing for
tokenizer compatibility. Corpus students never poll a growing source.

### JSON index

A replay flush index and a corpus chunk index share these fields, which let a reader
start with one small index read and then fetch only the blocks it needs:

| Index key | Meaning and purpose |
| --- | --- |
| `settings` | The shared [metadata](#metadata) of every part, stored once. Each data file also carries it in its own schema metadata, so the file stays self-describing. |
| `schemas` | Base64 Arrow IPC schemas (columns only, without settings), each distinct layout once. Usually one; a second appears only when some writers' `loss_mask` is float32 and others' bool. Readers decode blocks with these, never fetching a data file's footer. |
| `parts[].path` | The data file, relative to the flush or chunk directory. |
| `parts[].schema` | Position of the part's schema in `schemas`. |
| `parts[].size` | Arrow file size in bytes. Bounds block locations; readers use the published value without a HEAD. It is not a content checksum. |
| `parts[].blocks` | Ordered array describing the file's Arrow record batches. Enables sample lookup and bounded range reads; a block's first row is the sum of the preceding `rows`. |
| `blocks[].rows` | Number of sample rows in the block. Used for planning and range/row-count validation. |
| `blocks[].offset` | Byte offset of the record-batch message in the Arrow file. |
| `blocks[].length` | Byte length to fetch for the complete block, including inputs and targets. |
| `blocks[].input_length` | Byte length of the block prefix needed for its input columns. Lets pipeline stages that need no targets avoid downloading them. |
| `blocks[].supervised` | Number of target rows, equal to the count of nonzero loss weights. Used to estimate supervised-token blend shares without decoding inputs; not used to compute the training loss. |

A reader fetches each block with one ranged read, or only its input columns (the first
pipeline stage, and middle stages for packed data, never download targets). Keeping one
file per writer during Megatron production helps identify which writer produced a
missing or corrupt file, without imposing that layout on corpus consumers.

Index byte-range validation and short range-read checks detect many truncated files.
Readers use their published index snapshot; replacing files underneath them is unsupported.
Same-size content changes are not guaranteed to be detected. Supervised-token reporting for a
partially selected block uses its average per-sample count and is approximate.

#### Consolidated corpus chunk index

| Key | Meaning and purpose |
| --- | --- |
| `chunk_version` | Currently `1`; versions the consolidated publication layout. |
| `settings`, `schemas` | As in the [JSON index](#json-index). |
| `parts` | Nonempty ordered list of completed parts, with the fields of the [JSON index](#json-index). Empty writers are omitted. |
| `parts[].path` | Unique relative path within this chunk. Absolute paths and parent traversal are rejected. |
| `producer` | Optional producer-specific resume information. Corpus consumers do not use it to locate samples. |
| `producer.name` | Megatron writes `megatron`; another producer may omit this object or define its own resume fields. |
| `producer.start_iteration`, `producer.end_iteration` | Megatron's executed iteration interval, with an exclusive end. Used to validate tracker boundaries, gaps, overlaps and job ownership. |
| `producer.global_batch_size` | Converts teacher iterations to original source positions. Fixed on producer resume; the rank layout and flush interval may change. |

The rest of this section is the producer-neutral specification. Megatron is one producer;
other producers (for example a vLLM-based dumper) and consumers (for example ModelOpt's
Hugging Face loader) implement the same rules. `format/` has no Megatron dependencies and
can be reused directly, as can `format/contract.py` and `format/arrow.py`, which import
nothing from Megatron. Golden dumps under `tests/unit_tests/training/distillation/v3_fixtures/` must decode
identically in every implementation.

### Metadata

The Arrow schema metadata key `offline_kd` contains a JSON object. The following is
an illustrative **corpus** file's metadata; the fingerprint placeholder represents the
canonical digest described under [Tokenizer fingerprint](#tokenizer-fingerprint):

```json
{
  "format_version": 3,
  "contract": {
    "tokenizer": {"sha256": "<canonical tokenizer SHA-256>"},
    "attention_mode": "causal",
    "prefix_stable": true,
    "features": [],
    "num_samples": 100000
  },
  "recorded": {
    "teacher": "/checkpoints/teacher@2000",
    "seq_length": 4096,
    "padding_divisor": 1,
    "data": {"kind": "corpus", "path": "/datasets/web_crawl"},
    "seed": 1234,
    "builder": "GPTDataset"
  },
  "provenance": {
    "producer": "megatron",
    "teacher_precision": "bf16",
    "top_k": 128,
    "top_p": null,
    "min_k": 1,
    "save_dtype": "fp16",
    "cp_size": 1,
    "save_interval": 8
  }
}
```

| Top-level key | Purpose and validation |
| --- | --- |
| `format_version` | Required, currently `3`. Selects V3's interpretation rules: aligned next-token targets, full-vocabulary T=1 logprobs, sentinels and stripped padding. Other versions are rejected. |
| `contract` | Required file interpretation and compatibility settings. Missing required fields or incompatible values fail validation. |
| `recorded` | Optional dataset/run description. Replay differences produce warnings. Corpus writing and planning additionally enforce the sample-order fields listed below within each source. |
| `provenance` | Optional, free-form diagnostics. Its values never select a decoder or impose student compatibility constraints. |

#### Contract fields

Every file stores its inputs next to its targets, so a file is self-consistent on its
own. Settings needed to interpret a file are required (`contract`). Files in one replay
cache or corpus source must agree on them. Across sources in a corpus blend, token
identity, attention mode, prefix stability and features must agree. Replay writer layout lives
in each flush index; neither mode needs it in the file contract. The blend manifest
records its shared contract separately:

| Key | Meaning and reason for storing it |
| --- | --- |
| `tokenizer` | Object describing the token-ID space through the field below. Stored token IDs and targets must have the same meaning for the student. |
| `tokenizer.sha256` | Fingerprint of the complete token-to-ID mapping and true vocabulary size (see [Tokenizer fingerprint](#tokenizer-fingerprint)). Prevents accepting different tokenizers merely because their vocabulary sizes happen to match. |
| `attention_mode` | `causal`, `causal_eod_reset` or `isolated_segments` (see [Context](#context)). Prevents changing the context available to each teacher/student position. |
| `prefix_stable` | Whether a retained prefix preserves the teacher's distributions. False for length-dependent position scaling such as dynamic NTK RoPE or LongRoPE's short/long switch. Megatron currently writes true. Shortening a longer sample requires true. |
| `features` | Must-understand extensions the file uses beyond plain text; empty today. A reader rejects any feature it does not support, so data such as future image references or multi-dimensional positions is never silently read as plain text. Additive extensions declare a feature (files without it stay readable by every V3 reader); incompatible changes bump `format_version` instead. Sources of a blend must list the same features. |
| `first_iteration` | Replay only: teacher iteration where the intended dump begins. Separates a deliberate nonzero start from a missing initial range. Frozen replay teachers use zero. |
| `global_batch_size` | Replay only: the teacher's global batch size, fixed for a cache. Converts flush iterations to sample positions. |
| `num_samples` | Corpus only: real samples in the source epoch. The sum of published part rows must match it exactly. Fillers are removed before writing. Counts prepared GPT windows or SFT rows, not necessarily raw documents or conversations. |

Each replay index's `writers` and `writer_mbs` describe how that flush's samples are
spread over its parts. The teacher's global sample `x` (counting from the flush start,
`G = global_batch_size`) lies in teacher iteration `x // G`; with `y = x % G`, it is in
writer `(y // writer_mbs) % writers`, at row
`(x // G) * (G // writers) + (y // (writer_mbs * writers)) * writer_mbs + y % writer_mbs`
of that writer's part. Replay reads each iteration writer by writer (see
[Batch and parallelism changes](#batch-and-parallelism-changes)) and reports the
teacher's sample index as `sample_id`. Corpus consumers do not use this formula; their
plan points directly to selected file and block rows.

For example, if the only published flushes cover iterations `[100, 200)` and
`[200, 300)`, `first_iteration=0` means the initial `[0, 100)` is missing, while
`first_iteration=100` means those flushes form a valid start. File names alone cannot
distinguish the two intentions. Student replay positions start at zero even for a
nonzero teacher start.

`format_version` 3 implies T=1 log probabilities and stripped padding (see
[Stored records](#stored-records)).

#### Recorded settings

`recorded` settings describe how the data was produced. They are optional for other
producers. Replay reports differences by name. Within one corpus source, `data`, `seed`,
`builder`, `seq_length` and `padding_divisor` must remain identical across files and resumed
or parallel dump jobs: splicing different sample streams would break one-epoch coverage.
These fields may differ freely between separate sources. Changing source contents in
place is not detected; use a new source directory for a revised dataset.

| Key | Meaning and purpose |
| --- | --- |
| `teacher` | Checkpoint identity, e.g. `/ckpts/teacher@2000`. Helps diagnose mixed teachers; not used to decode targets or require a matching student. |
| `seq_length` | Teacher dataset window/pack length. A corpus guard because changing it changes sample construction. Student lengths are checked against actual stored samples rather than this recorded value. |
| `padding_divisor` | Teacher per-segment padding granularity, or `1` for non-SFT data. A corpus guard because padding can affect which segments fit before truncation. Students calculate their own padding divisor. |
| `data` | Replay's path-agnostic blend description, or corpus's full source path/URI, or mock identity. A corpus guard against appending another source under the same source name. Students read the stored inputs rather than reopening this path. |
| `split` | Replay-only original dataset partition (`--split`), for warnings and provenance. Not needed to load saved samples. Omitted from corpus files, whose source is unsplit. |
| `seed` | Teacher dataset-construction seed. A corpus guard: changing the underlying dataset's construction or shuffle for a later range can duplicate some original samples and omit others. The corpus wrapper adds no shuffle. Students use their own scheduling seed. |
| `train_samples` | Replay-only requested teacher sample budget (`--train-samples`, or train iterations × global batch size), for provenance/warnings. It does not determine published availability. Omitted from corpus files, whose epoch size is `contract.num_samples`. |
| `builder` | Producer's dataset-construction label. Megatron currently writes the hard-coded labels `GPTDataset`, `MockGPTDataset`, or `SFTDataset` (including mock SFT). A coarse corpus guard within one source; other producers need not use Megatron class names, and separate sources may differ. It does not fingerprint every preprocessing option. |

The `data` object has a `kind` tag and one of these representations:

| `data.kind` | Additional fields | Purpose |
| --- | --- | --- |
| `corpus` | `path`: canonical local path or unchanged storage URI | Identifies the single source being dumped. Contains no weight. |
| `blend` | `blend`: `[[weight, source_basename_without_extension], ...]` | Describes the original replay teacher's blend for diagnostics. These weights are not a corpus sampling policy. |
| `blend_per_split` | `train`: the same weighted-name representation for the training split | Describes replay's original split-specific training blend. |
| `mock` | `mock: true` | Identifies synthetic source data; the boolean duplicates the tag and is diagnostic. |

Recorded settings describe the source but do not checksum it. They cannot establish
identity after an in-place data change, or detect every change in tokenizer templates
or preprocessing code.

#### Producer provenance

`provenance` is free-form and never compared. Omitting these fields does not change
decoding or student training; they explain how the stored targets were produced.

| Key | Meaning and purpose |
| --- | --- |
| `producer` | Writer implementation, currently `megatron`. Does not select a framework-specific decoder. |
| `teacher_precision` | Teacher execution numerics, e.g. `bf16` or `bf16+fp8:e4m3/delayed`. Useful when comparing target distributions. |
| `top_k` | Requested maximum retained entries per target row. Actual K is already in Arrow's fixed-size-list type and can be smaller if the requested K exceeds the vocabulary. |
| `top_p` | Optional nucleus-filtering threshold, or null. Stored sentinels and tail fully describe the resulting masked rows without this setting. |
| `min_k` | Minimum entries retained by nucleus filtering. Records the production policy; no additional loading behavior. |
| `save_dtype` | Stored target value precision, `fp16` or `fp32`. Duplicates the actual Arrow value type for inspection. |
| `cp_size` | Teacher context-parallel size. Diagnostic only: V3 reconstructs canonical samples before storage, so the student need not match it. |
| `save_interval` | Teacher flush interval in iterations. Readers discover actual sample ranges rather than deriving them from this value. |

There is no `range_end` metadata field; the running job derives its range from its start
iteration and `--exit-interval`.

### Stored records

Within each segment, the writer drops the trailing run of positions with zero loss
weight. Under causal attention no kept position attends to them and they are never
scored, so this is lossless; it removes dataset padding (per-document and pack tails) and
trailing masked turns alike. Leading or inner zero-weight positions (prompts) are kept as
context. Consequently every stored segment ends on a scored position.

Targets are stored only for positions with nonzero loss weight: target row `i` of a
sample belongs to its `i`-th such position, in token order, and the row count must equal
the number of nonzero weights. Context-only positions such as prompts and earlier
conversation turns carry tokens but no target rows, so a long conversation supervised
only on its final answer stores rows for the answer alone.

Every column is a `large_list` with one entry per sample; all input columns are always
present:

| Input column | Encoding | Purpose |
| --- | --- | --- |
| `tokens` | int32 token IDs; an empty sample is allowed | The exact teacher inputs, equivalent to HF `input_ids`. Replaces the original input dataset during student training. |
| `labels` | int32, next-token label at each position | Preserves CE supervision, including a final label that may not occur in the stored input sequence. Already shifted relative to inputs. |
| `position_ids` | int32 | Preserves teacher positioning and resets when reconstructing the student batch. |
| `loss_mask` | bool, or float32 for fractional weights; one type per file | Defines scored positions, target-row alignment and loss weighting. Zero-weight prompts remain valid context. It is authoritative even when labels alone do not reveal the scoring mask. |
| `segments` | int32 positive lengths summing to the sample's token count | Attention boundaries: causal attention never crosses a segment. Packed sequences store one segment per packed sequence (re-padded for the student); EOD-reset samples one per document, ending right after each EOD token; other samples a single segment. |

Arrow's outer list offsets preserve sample boundaries; no separate stored
`sample_offsets` tensor is needed. There is no `cu_seqlens` column: cumulative segment
lengths reconstruct it after applying the student's padding. Dense attention masks are
not stored; readers build them from the segments, so no EOD token ID is needed. The loss mask describes scoring independently of those boundaries.

A target row with no valid entry (all sentinel)
contributes zero KD loss; its stored loss weight still controls CE supervision.
Student-inserted padding has zero loss weight for both losses. The student places target
rows back at their positions; positions without a row get sentinel targets.

### Target contract

- Target row `t` stores the distribution from the output-layer logits at input position
  `t`, predicting the next token. Producers using prompt-token scores (e.g. vLLM
  `prompt_logprobs`, which score token `t` given the prefix) shift by one.
- Values are log probabilities at **T=1** normalized over the tokenizer's vocabulary
  (`len(tokenizer)` entries), followed by top-K selection and optional top-P masking.
  Vocabulary padding is excluded: Megatron pads its output layer (for example 128,512
  entries for a 128,256-token tokenizer at TP=8) and drops those logits before the
  softmax and top-K, so every stored index is a real token and producers that pad
  differently describe the same distribution.
  They are never renormalized over K. Producers must supply raw T=1 targets; V3 has no
  separate temperature field and cannot identify arbitrary temperature scaling from the
  probabilities alone.
- The order of a row's K entries is unspecified (Megatron happens to write them in
  descending order). A consumer that keeps fewer than K entries must select them by
  value and fold the rest into the tail: `tail_k = logaddexp(tail_K, logsumexp(dropped))`.
- Every row has exactly K entries. A logprob of `-1000` marks a masked or unavailable
  entry; its decoded index must be ignored. Rows with fewer than K available entries are
  filled with it. K is fixed within an Arrow file; files from different sources may use
  different K. Readers pad narrower rows with masked entries when constructing a batch,
  without changing their stored tail.
- `tail` (required) is the log of the
  probability mass outside each row's retained entries, including entries masked by
  top-P: `log(1 - sum(exp(retained)))`. Writers compute it from full-precision log
  probabilities **before** casting values to `save_dtype` (`format.contract.tail_logprob`);
  computing it afterwards from rounded values distorts small tails of confident rows
  (with fp16 values, a 0.1% tail can be off by about 2%). A row whose
  distribution is fully retained stores `-1000`. Readers reject a stored tail unless
  `sum(exp(retained)) + exp(tail)` is within 0.05 of 1 for every row.
- The loss uses the tail as the teacher's ghost bucket against the student's mass outside
  the same entries.

| Target column | Encoding (per sample, one entry per target row) | Purpose |
| --- | --- | --- |
| `values` | `fixed_size_list<float16 or float32, K>` | Retained log probabilities; `-1000` marks entries the loss ignores. Actual K and dtype are carried by this Arrow type. |
| `indices_low` | `fixed_size_list<uint16, K>` | Lower 16 bits of the vocabulary IDs corresponding to `values`. |
| `indices_high` | `fixed_size_list<uint8, K>`; present for `u16+u8` encoding | Bits 16–23, required to represent IDs above 65535. Sentinel entries' decoded IDs are ignored. |
| `tail` | float32, required | Teacher probability mass outside retained entries for the mandatory ghost bucket. Preserves the residual calculated before value rounding. |

Columns start with the input columns in this order: `tokens`, `labels`, `position_ids`,
`loss_mask`, `segments`. Input-only reads select them by position and fetch only the
byte prefix that holds them, so they must stay first and in order; a new input column
goes after them but before the target columns, so that `input_length` still covers it.
Target columns follow: `values`, `indices_low`, `indices_high` when present, and `tail`.
Readers select columns by name and ignore columns they do not know. A column that must
not be ignored is declared in the contract's `features`.

The index encoding is derived from the tokenizer size: `u16` up to 65536 tokens, else
`u16+u8` (up to `2**24`). There is no separately stored `index_encoding` metadata key.

The `-1` selection sentinel encodes as all ones. Readers validate the row counts, the
encoding against the tokenizer size, and that valid entries index below it. TP gathering
in the Megatron saver uses FP32 transport, exact for every supported index. V1/V2 keep
their 17-bit encoding.

### Context

| `attention_mode` | Context construction |
| --- | --- |
| `causal` | Causal attention over each sample (one segment) |
| `causal_eod_reset` | Causal attention within each document (one segment per document) |
| `isolated_segments` | Causal attention within each packed sequence (one segment per sequence) |

All three are causal attention within the stored segments. The mode tells the student
which runtime path to reproduce: a sample-wide or EOD-reset dense mask, or packed
sequences that are re-padded per segment.

Megatron derives the mode from its dataset path: `reset_attention_mask` without a
dataloader attention mask still yields `causal`. Students must reproduce the mode.
`loss_mask` controls scoring, not attention; a zero-weight prompt still supplies context.

### Tokenizer fingerprint

`sha256` hashes the complete token-to-ID mapping and the tokenizer size, serialized with
`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` as UTF-8.
For example, a three-token tokenizer would use this object:

```json
{"vocab": [["<bos>", 0], ["<eos>", 1], ["hello", 2]], "size": 3}
```

For Hugging Face tokenizers, `vocab` is `get_vocab()` (including added tokens) sorted by
ID and `size` is `len(tokenizer)` (`format.contract.hf_tokenizer_identity`). Megatron
fingerprints its wrapped Hugging Face tokenizer the same way. Special-token roles (which
token is pad, unk, bos or eos) are excluded: stored data never depends on them, and
training scripts commonly assign a pad token, such as EOS, to a tokenizer without one.
The special tokens themselves are part of the mapping. Normalizers, pre-tokenizers and
chat templates are excluded because inputs are stored as IDs.

### Writing V3 from vLLM

A non-Megatron teacher writes the same files, filling the required settings and whatever
recorded settings and provenance (including `producer` and `teacher_precision`, e.g.
vLLM's `dtype` and `quantization`) it can. The writer owns tokenization and packing; vLLM
only scores token IDs.

**Scoring existing documents (default).**

1. Tokenize each document with the teacher's Hugging Face tokenizer (apply the chat
   template, if any) and append EOS. Pass the IDs to vLLM as `prompt_token_ids` with
   `SamplingParams(max_tokens=1, prompt_logprobs=K)`, configuring vLLM to return raw
   (unprocessed) logprobs (the `logprobs_mode` option in recent versions). vLLM requires
   at least one generated token; discard it.
2. Row `t` takes `prompt_logprobs[t + 1]`, so the last content token's row is the
   distribution over EOS. Keep exactly the top K entries (vLLM may add the prompt token's
   own logprob); fill missing entries with `-1000`. Compute `tail` from these
   float32 values before casting them to `save_dtype`, and keep only the rows of
   positions with nonzero loss weight.
3. Give the EOS position zero loss weight (it has no next token); the stripping rule
   removes it. Labels are the next tokens, with EOS as the last kept position's label:
   the stored segment then matches what a Megatron SFT dataset produces.
4. Set `loss_mask` to zero on tokens that are not trained on, e.g. from
   `apply_chat_template(..., return_assistant_tokens_mask=True)` for assistant-only loss.
   Shift this token mask with the labels: weight at input position `t` describes whether
   its label (token `t + 1`) is supervised, not whether input token `t` is an assistant token.
   Positions count from 0 within each segment.

**Teacher-generated responses.** To distill on responses the teacher writes (sequence-level
KD), make each segment prompt plus completion: completion rows come from the generated
tokens' `logprobs=K`; prompt positions have zero loss weight and need no rows, so
`prompt_logprobs` can be skipped. Targets must still be raw T=1 logprobs whatever the sampling temperature or top-P;
record sampling settings under `provenance`. A completion ending in EOS gets EOS as its
final label; one cut at `max_tokens` gets zero weight on its last position, which is
stripped. Completions are fixed at dump time; on-policy distillation (student-generated
data) needs a live teacher and is outside V3.

Without appending EOS, the single generated token's `logprobs=K` also provides the last
row, but its final label is then the sampled token rather than a data label.

**Layout.**

- Pack segments into samples with `attention_mode=isolated_segments`; store no padding
  or teacher DP layout. Set `num_samples` to the complete source's row count.
  `format/arrow.py` (`samples_batch`, `write_file`) writes each part and returns its
  part index; after all parts finish, number their schemas with `share_schemas` and
  publish the chunk (`settings`, `schemas`, `parts`) with `format/corpus.publish_chunk`.
  The optional `producer` resume object need not use Megatron's fields.
- A student checks each pack against its own length after re-padding every segment to
  its SFT divisor (`2·CP`, times TP with sequence parallelism), so leave headroom for the
  students you expect; record the headroom you used as `padding_divisor`.
- Fingerprint the tokenizer with `hf_tokenizer_identity`, and store only indices below
  `len(tokenizer)`. vLLM already removes its own tensor-parallel padding, but its
  log-softmax covers the checkpoint's `config.vocab_size`, which can exceed the
  tokenizer (Qwen2.5-0.5B: 151,936 vs 151,665 tokens). Drop retained entries at or
  above the tokenizer size and add their probability to the tail. Their remaining mass
  in the normalization is negligible for a trained model.
- Set `prefix_stable` to false when the model's `rope_scaling` depends on the sequence
  length (`"dynamic"`, or `"longrope"` when sequences may exceed
  `original_max_position_embeddings`), true otherwise.

### Size

Inputs cost about 12 bytes per token (tokens, labels and positions) plus the loss mask
(1 bit or 4 bytes), before zstd. FP16 targets take about `4·K + 4` bytes per scored token
with `u16` indices, or `5·K + 4` with `u16+u8`, before zstd; the high byte compresses to a small fraction of a byte per entry for typical
token IDs. Unscored context costs only its input bytes: a 60K-token conversation trained
on a 1K-token answer stores 1K target rows.

### Object storage

Each block is one ranged read (`StorageClient.read` with a byte range), unless a
whole part is cached locally (below). Replay fetches one consolidated index per uncached flush;
corpus readers take block byte ranges from their rank-local plan. Reading starts at the
block a resume needs, without fetching earlier ones. `--logits-load-msc-prefetch-depth`
sets how many blocks each active stream reads and decodes ahead, and
`--logits-load-decode-threads` how many decode concurrently. Replay streams continue
from one flush into the next, so prefetch never restarts cold. Only world rank 0 refreshes
the replay listing when the student reaches the known frontier. Corpus discovery
happens once during planning.

When the MSC profile has a cache, remote replay also downloads each stream's current
part, and then its next one, as whole files into that cache in the background, and reads
blocks from the local copy once its download finishes. Reading never waits for a
download; blocks use ranged reads until then. Ranks on a node share downloads through
the cache. Size the cache for about two parts per teacher stream on each rank (one
stream per teacher DP rank whose rows the student rank reads); a part evicted before it
is read falls back to ranged reads, with a warning. Corpus blends always use ranged
reads.

A background thread collates the next microbatch, and with CP = 1 pins it, while the
current one trains. Without batch-size ramp-up this includes the next iteration's first
microbatch, as long as it lies within the samples all ranks have agreed are available.
Target indices stay int32 on the host and across the TP broadcast, and are widened to
int64 on the GPU for the loss.

## Student corpus manifest

The manifest ("plan") is the student's materialized consumption schedule. World rank 0
lists each source once, validates every chunk index (one chunk JSON at a time), and
selects/repeats rows for the student budget, orders blocks and assigns them to lanes.
It does not change the source dump, add weights to its files, or need shared POSIX
storage: the plan lives only in memory and is rebuilt on resume. It writes no
`manifest.json` or other plan files.

The plan is a few compact NumPy tables rather than JSON indexes. Each block costs
28 bytes, each schedule piece 12 bytes, and each file its path plus 16 bytes, so a
25 TB corpus of 32 MiB blocks (about 1.6M blocks) plans in tens of MB on rank 0. A
block is decoded from its ranged bytes with the shared Arrow schema
of its column layout (a source may have a few, such as boolean or float loss masks, or
`u16` or `u16+u8` indices). Input-only reads still fetch only the input prefix.

World rank 0 plans and broadcasts the compact plan once. Each rank then keeps only its
rank-local plan (`blend.rank_plan`): the lanes its DP rank reads from the resumed sample
cursor `c` on (positions `c + (m * DP + r) * MBS + j` modulo `lanes`, which stay valid
when a resume changes DP or MBS) and only the blocks, files and schemas those lanes use.
When `lanes` is a multiple of DP × MBS each rank keeps about `1 / DP` of the plan;
otherwise a rank may need many or all lanes. Planning errors are broadcast so that all
ranks fail together. Within a source, chunks whose producer iteration ranges overlap are
rejected, since matching row totals could otherwise hide one range dumped twice.

The student checkpoint stores only the plan's hash in `args.logits_load_corpus_manifest_hash`,
alongside the normal consumed-sample cursor. Comparing this digest avoids checkpointing
the potentially large old schedule solely to compare it field by field. A mismatch
reports a changed plan without identifying each changed field.

### Manifest fields

| Key | Meaning and purpose |
| --- | --- |
| `manifest_version` | Currently `5`: compact in-memory tables with shared schemas. |
| `config` | Copy of the resolved blend configuration; field meanings are below. Megatron uses its corpus root to locate files. |
| `budget` | Requested student sample count before rounding up to whole lanes. Descriptive only; not part of the hash. |
| `lanes` | Number of streams, `L`. Global sample position `p` maps to lane `p % L` and offset `p // L`, independently of student DP. |
| `lane_samples` | Equal number of samples assigned to each lane. Total planned capacity is `lanes * lane_samples`, at least the requested budget. |
| `contract` | Shared tokenizer, attention mode, prefix stability and features. Writer layout is excluded. |
| `sources` | Per-source reporting and provenance summaries; `files.source` indexes this list. |
| `schemas` | Serialized Arrow schemas (without settings metadata), one per distinct column layout. |
| `files` | Columns `source` (int32), `path` (explicit source-relative Arrow path such as `chunk-000000000128-000000000256/part-000001.arrow`; the plan never interprets its parts), `size` (int64) and `schema` (int32). |
| `blocks` | One 28-byte record per block: `file`, `rows`, `supervised`, `offset` (int64), `length` and `input_length` (from the chunk index). |
| `lane_ids`, `lane_starts` | Lanes held (all of them in a whole plan); lane `lane_ids[i]` has pieces `segments[lane_starts[i]:lane_starts[i + 1]]`. |
| `segments` | Schedule pieces `(block, first, end)`: rows `[first, end)` of a block, in lane order. Unrelated to the attention `segments` column stored inside Arrow. |
| `rank` | `null` for a whole plan; `{dp_rank, dp_size, micro_batch_size, start}` for a rank-local plan. |
| `hash` | SHA-256 of the whole plan, carried by every rank-local plan (see below). |

The hash covers the shared contract, the file table (source name, path and size), the
block table, lane count, lane length and the lane pieces, but not the requested budget
or data-file contents: a budget that rounds to the same lanes resumes, and it is not a
corruption checksum. The absolute corpus root and reporting fields are excluded,
allowing the same file layout and schedule to be read from a replacement root. Resume
still requires equivalent data in that replacement.

### Blend configuration in `config`

| Key | Meaning and purpose |
| --- | --- |
| `corpus` | Root path/URI containing the source directories. |
| `sources` | Mapping of source directory names to positive relative weights in samples, e.g. `{"web_crawl": 3, "math_sft": 1}`. Used to allocate student consumption, without changing source files. |
| `seed` | Student seed for selecting/repeating and ordering source blocks. Independent of the teacher's recorded dataset seed. Defaults to `1234`. |
| `lanes` | Requested stream count, default `64`; duplicated at manifest top level after planning. Ideally a multiple of student DP times microbatch size for exclusive lane ownership. |

### Reporting summaries in `sources[]`

| Key | Meaning and purpose |
| --- | --- |
| `name` | Source name, also the corresponding directory/configuration key. |
| `samples` | Realized number of student samples allocated to this source. |
| `available` | Number of real source samples available before any repetition, excluding fillers. |
| `passes` | Number of source passes needed for the allocation, including a final partial pass. |
| `supervised` | Estimated supervised-token count of the selected allocation, using block statistics. |
| `teacher` | Copy of `recorded.teacher`, or null, retained for source provenance. |
| `share` | Realized sample fraction of the entire plan. |
| `supervised_share` | Estimated supervised-token fraction of the entire plan. |

Requested weights are read from `config.sources` for logging; no additional `weight`
copy is stored in each source summary.

## Checkpoint resume

Student checkpoints use Megatron's normal consumed-sample cursor and saved CLI settings,
plus the shuffled extent when shuffling. Sequential loading resumes at the saved cursor
and discovers new published groups. Prefetched microbatches do not advance the
checkpoint cursor. Students need only read access to cache storage.

You may change `--logits-load-dir` on resume to use a replacement dump. Resume uses the
same logical sample cursor in the replacement directory; it continues identically when
the replacement preserves the same sample order (for shuffled runs this also includes
the same group boundaries and per-group writer layouts). Changing shuffle settings or
sequence length on resume is rejected because it changes the replay plan. Start a new
student run with `--finetune` to select a different plan. A training teacher whose
checkpoint cursor exceeds its published range must resume an earlier checkpoint or create
a new cache directory.

## Initial scope and validation

The adapters support ordinary fixed-length GPT pretraining and fixed-size packed SFT,
including the corresponding hybrid-model entrypoint. Runtime packing, variable-length
dataset adapters, hybrid CP, CUDA graphs, schedule-plan overlap, dataset phase
transitions, and custom dense attention masks are rejected. MTP teachers store only
their main head's targets; MTP students distill their main head and train their MTP
heads with the ordinary MTP loss. Top-P filtering retains uniform K and its value sentinels, and the accepted
teacher attempt reports `avg-logprobs-kept` just as V2 does.

The unit tests exercise the producer-neutral format (index encodings, padding stripping and
re-padding, the Arrow file and index layout, metadata contract, tokenizer fingerprint,
golden fixtures), exact input/target pairing, reshuffling and its checkpointed extent,
DP/MBS changes, ramp-up, prefix shortening, CP token maps and per-CP-rank target shards,
publication and holes from parallel jobs, the collective replay frontier, one ranged read
per block (and input-only prefixes), Megatron-style dump restarts that rewrite their range,
corpus part upload reports and chunk publication, filler removal,
mismatched-settings detection, and differentiable sparse KL. They need no GPU but import
Megatron, so run them in the CI container like the rest of the unit tests:

```sh
python -m torch.distributed.run --nproc_per_node=1 -m pytest -q \
    tests/unit_tests/training/distillation -k "v3 or native"
```

The native teacher/student integration regression covers V2, V3 replay and V3 corpus
with real asynchronous dumping, KD updates and ordinary LM validation. Run it on a GPU:

```sh
python -m torch.distributed.run --nproc_per_node=1 -m pytest -q \
    tests/unit_tests/training/test_config_only_offline_kd.py
```

GPU training, distributed collectives, and MSC integration still require validation.
When allocation is available, compare a deterministic V2/V3 unpacked run, exercise
TP/CP/PP (including virtual stages), test packed CP compatibility, run two parallel
frozen teacher jobs with a trailing sequential student, and interrupt/resume across range
boundaries.

## Implementation map

The top-level modules in `megatron/training/distillation/` isolate configuration
(`config.py`), storage and remote whole-file lookahead (`storage.py`), shared-memory
staging (`shm_buffer.py`), producer-owned packed token selection/restoration (`packed.py`),
teacher capture and async savers (`saver.py`), replay and corpus readers (`reader.py`),
paired KD loss and student logits capture (`loss.py`),
and runtime/corpus lifecycle hooks (`runtime.py`, `corpus_runtime.py`). Legacy V1/V2
tar-based savers, readers, and resharding utilities live under `legacy/`. The
producer-neutral parts (target encodings, tokenizer fingerprint, metadata validation,
the Arrow file and index layout, and the corpus blend planner) live in `format/`, which
imports nothing from Megatron during local/HF use.
Small hooks in `arguments.py`, `training.py`, `checkpointing.py`, `pretrain_gpt.py`, and
`pretrain_hybrid.py` select the V3 path.

`config.py` validates/normalizes native recipes and resolves V3's shared settings through
the live run configuration and sample counters through `TrainState`; V3-specific flags
remain in the CLI namespace. `build_validation_datasets` in `runtime.py` uses the shared
GPT dataset provider for validation-only student data; its read-only split view suppresses
training without changing validation boundaries or mutating the run-owned dataset config.

Packed teacher inputs are captured before TP transfer and then bound to the actual
Core `ContextParallelBatch.source_token_indices` after CP batching. Original physical
source boundaries remain distinct from CP/SP output padding. The saver gathers targets
and tails, reusing the producer's complete index table rather than communicating another
copy of that table. Student replay and corpus loading retain CP0 reading, background
collation, and target scattering; their CPU prefetch uses Core's same packed source-index
builder once per microbatch for all CP ranks. The selected boundary is `global_cp_layout`,
independent of the layouts used inside attention and mixer modules. These indices are
runtime metadata and are not added to the Arrow format.
