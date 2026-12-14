{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Persisted Full-Iteration CUDA Graphs

A training job with `--cuda-graph-impl full_iteration` runs `--cuda-graph-warmup-steps` eager
iterations and then captures the whole forward-backward iteration as one CUDA graph per rank. Every
restart of the job pays for that warmup and capture again. With persistence, a job saves its
captured graph into an archive (SAVE), and a later job of the same configuration rebuilds the graph
from the archive and replays it from its first step (LOAD), without warmup or capture.

Persistence runs on the `cgreuse` runtime, a package in this repository
([`cgreuse/`](https://github.com/NVIDIA/Megatron-LM/tree/main/cgreuse)). Its README explains how
graphs, memory and NCCL calls are saved and rebuilt.

## Usage

Install the `cgreuse` package in the job's environment and preload its hook in every rank:

```bash
pip install --no-build-isolation --no-deps ./cgreuse
CGREUSE=$(python -c 'import cgreuse, os; print(os.path.dirname(cgreuse.__file__))')
LD_PRELOAD=$CGREUSE/libcgreuse_hook.so torchrun ... pretrain_gpt.py ... \
    --cuda-graph-impl full_iteration \
    --cuda-graph-persist-mode auto \
    --cuda-graph-archive-dir /path/to/graph_cache
```

`torchrun` and `srun` pass `LD_PRELOAD` on to the ranks. The hook has to be preloaded: it
interposes CUDA driver and NCCL functions, which a library loaded later cannot do. Persistence
reads Megatron's parsed arguments: the config-only training entry point stops with an error when
`cuda_graph_persist_mode` is set.

| Argument | Values | Meaning |
|---|---|---|
| `--cuda-graph-persist-mode` | `none` (default), `save`, `load`, `auto` | `save`: warm up and capture as usual, then archive the graph. `load`: rebuild the archived graph instead of warming up and capturing. `auto`: load when the archive matches the job's configuration, otherwise warm up, capture and save it for the next job (a graph cache). |
| `--cuda-graph-archive-dir` | a directory | Where the archives are kept, one per stage. |
| `--cuda-graph-persist-strict` | flag | A job that cannot use persistence (an unsupported configuration, an archive directory it may not use), or a LOAD that is refused or given up after mapping, stops with an error instead of falling back to warmup and capture. For tests: a LOAD that fell back still trains correctly. |

### What a job does

- Before its first device allocation (ahead of NCCL's initialization), Megatron chooses the window
  of virtual addresses this process allocates in: the window that the archive's `WINDOW` file
  does not name, or window 0 without an archive. It also offers the hook to NCCL as its tuner
  plugin. `CGREUSE_WINDOW`, when set, overrides the choice; a window that an allocation fixed
  before Megatron chose one stops the job with an error.
- The archive directory must belong to the job's user, with no write permission for group or
  others. Otherwise the job runs without persistence, and its log says why. An archive in it with
  a file or directory that others can write is refused. What SAVE writes is readable by its owner
  only: an archive holds the graph's memory, the input batch of the capture among it.
- An archive is published only once every rank has written its part; until then, no LOAD sees it.
  Two jobs that save the same stage at once each publish their own, one after the other, and a
  LOAD reads one of them, the same on every rank.
- A SAVE that fails on any rank (for example a full disk), also while it completes the archive
  after the capture, is withdrawn on every rank, and training goes on with the graph it captured.
- A process that has LOADed does not save: its relocated state would put a new graph in both
  windows.
- A LOADed graph that the program resets (the MoE paged stash does when it overflows) gives its
  memory back, except what Python still holds, and its stage warms up and captures natively.
- A graph runs the number of microbatches it was captured with. When a step runs another number
  (a batch size schedule that goes on without a restart), the wrapper drops the graph, captured or
  LOADed, and the stage warms up and captures again.

## When an archive matches

An archive matches a job when its fingerprint matches: the arguments, the software versions
(PyTorch, CUDA, NCCL, Transformer Engine, Megatron Core, Python), the GPU, and a digest of the
source code (`megatron/core`, `megatron/training`, the entry script and `cgreuse`). Every argument
counts but those that jobs of one configuration may set differently without changing its graph
(`FINGERPRINT_EXCLUDED` in `megatron/core/full_cuda_graph_persist.py`: paths of data, checkpoints
and logs, when a job saves, evaluates or stops, the optimizer's hyper-parameters and schedule,
seeds, logs made outside the graph). The step must also run as many microbatches as the graph was
captured with: with a batch size schedule, a job that resumes at another number warms up and
captures anew, as a native job does.
Environment variables are not part of the fingerprint. The graph's NCCL calls make the choices
recorded at SAVE, but for other variables that select kernels or communication (for example
Transformer Engine's `NVTE_*` switches), give jobs that set them differently archive directories
of their own.

Before LOAD maps anything, every rank checks the archive's state by name and size, the generators
and process groups its graph uses, every file by size and CRC-32 (`meta.json` too, against
`meta.json.crc32`), and the memory it will map; all ranks agree on the result. A mismatch or a failed
check is a refusal: the job warms up and captures as usual (and with `auto`, saves a new archive).

Python state that warmup creates and that the program uses afterwards (for example the trackers
that logging reads, MoE metrics, the paged stash's state) is recorded at SAVE in a journal and
applied at LOAD (`megatron/core/full_cuda_graph_journal.py`). State the journal cannot carry fails
the SAVE, so the next job captures natively rather than running without it.

### The first-step check

A job that saves a checkpoint writes the loss and gradient norm of its next step next to the
checkpoint (`<save>/fullcg_steps/iter_<N>.json`). A job that stops right after saving runs that
step anyway, neither logged nor saved, only to write them. A LOAD that resumes from that checkpoint
compares its first step with them:

- in deterministic mode, bit for bit;
- otherwise within a relative tolerance: 1% for the gradient norm and 0.1% for the losses, ten
  times the largest differences measured between the first step of a native run resumed from a
  checkpoint and the step the saving job ran;
- without a reference (a job killed between its checkpoint and the next step), the step must be
  finite.

Until the check passes, each rank of the LOAD keeps a fault marker of its own in the archive. A
failed check, a crash or a hang leaves it; the failed check stops the job, and the next start
refuses the archive while any marker is there, also one it cannot read, and captures natively
(with `auto`, it then saves a new one). Another job that LOADs the same archive at the same time
removes only its own marker.

## Environment variables

| Variable | Meaning |
|---|---|
| `MCORE_FULLCG_NCCL_STRICT` | `1` (default in deterministic mode): a LOAD whose NCCL calls did not make the saved choices, or had none to make because the tuner plugin was not active, is given up on every rank, and the stage captures natively. `0`: a warning. |
| `MCORE_FULLCG_FIRST_STEP_RTOL` | The first-step check's relative tolerance for every value, in place of the defaults. |
| `MCORE_FULLCG_DERIVED_CACHES`, `MCORE_FULLCG_DERIVED_STATE` | Derived state (state that no checkpoint restores) that LOAD restores from the archive (caches that warmup built) or keeps as its own (training state): `fnmatch` patterns on names, comma separated. |
| `MCORE_FULLCG_DERIVED_UNDECLARED=keep` | Derived state that warmup changed and that then stayed unchanged, but that no pattern names, keeps the archive (LOAD keeps its own value) instead of withdrawing it. |
| `MCORE_FULLCG_DERIVED_SAMPLES` | Iterations after the capture during which SAVE watches derived state (default 2). |
| `MCORE_FULLCG_JOURNAL_IGNORE` | Paths that the journal leaves out on purpose (LOAD keeps its own value): `fnmatch` patterns, comma separated. |
| `CGREUSE_AUDIT=1` | After SAVE, watch eager GPU work for access to graph memory that a LOAD process would not restore, and report it. |
| `MCORE_FULLCG_AUDIT_ITERS` | Iterations the audit watches (default 2). |
| `MCORE_FULLCG_AUDIT_STRICT=1` | An audit with findings withdraws the archive. |
| `CGREUSE_POISON=0xff` | A test: LOAD fills the memory it maps without contents with this byte. A deterministic LOAD that stays bit for bit equal to native shows that its steps read none of that memory before writing it. |

The `cgreuse` README lists the runtime's own variables.

## Limits

- One LOADed stage per process: validation, or any second stage, warms up and captures natively.
- The optimizer step is not part of the graph. The gradient conversion for the optimizer
  (`FullIterationGradCopy`), which normally reuses the full-iteration graph's memory pool, gets a
  pool of its own with persistence: a LOADed graph has no PyTorch pool. Its results, the
  optimizer's float32 gradients, then take memory of their own.
- Result checks that the rerun state machine records while capturing are saved with the graph,
  their functions by name (functions of a module, methods of the rerun state machine, or
  `functools.partial` of these with plain arguments), and rebuilt at LOAD. A check of another kind
  fails the SAVE.
- FP8 and NVFP4 training without FP8 or FP4 weights: the journal cannot carry Transformer Engine's
  quantized copies of the weights, which warmup makes, so SAVE withdraws the archive. With
  `--fp8-param-gather` or `--fp4-param-gather` the weights are those copies, and persistence works.
- Not supported (the job runs without persistence, and its log says why): NCCL user buffers and
  symmetric memory (`--use-nccl-ub`, `--gtp-remat-nccl-ub`, `--gtp-expert-remat-nccl-ub`), the
  MoE transports whose buffers come from constructors that LOAD does not run again (the flex
  dispatcher's `deepepv2` and `ncclep` backends, the MoE megakernel), and in-process restart
  (`--inprocess-restart`). HybridEP is supported.
- Random numbers: LOAD advances Megatron's generators (the default one and those of its RNG
  tracker). A graph that draws from another generator is not saved.
- Memory the graph reads that is neither state nor scratch is saved by content, up to 1 GiB per
  allocation (`CONTENT_MAX` in the `cgreuse` README); a larger one fails the SAVE. Only buffers
  that their owner declares workspaces (Megatron-FSDP's parameter buckets) are left out, and a
  LOAD fills them with 0xff.
- Rotary embeddings' cached positional embeddings are left out of the journal: the graph reads the
  embeddings that warmup cached, which the archive holds by content, and a LOAD process fills its
  own cache again on its next eager forward pass.

## Testing a new configuration

Run the configuration three times in deterministic mode (`--deterministic-mode`): natively, with
`--cuda-graph-persist-mode save`, and with `--cuda-graph-persist-mode load
--cuda-graph-persist-strict` and `CGREUSE_POISON=0xff`. The losses of all three must be equal bit
for bit. The functional test `gpt3_mcore_te_tp2_cuda_graph_persist_1node` does this for a small GPT
with tensor parallelism and the distributed optimizer.
