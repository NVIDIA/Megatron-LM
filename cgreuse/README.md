# cgreuse: CUDA graphs saved in one process and rebuilt in another

cgreuse saves a captured CUDA graph together with the memory it names, so that a later process of
the same program and configuration can rebuild and replay the graph without warming up and
capturing it again. It is built for the full-iteration CUDA graphs of Megatron-LM training
(`--cuda-graph-impl full_iteration`), whose warmup iterations and capture are paid again at every
start of a job. The package does not depend on Megatron-LM.

## How it works

- A preloaded hook (`libcgreuse_hook.so`) puts every device allocation of a process into one of
  two windows of virtual addresses (window 0 or 1, chosen before the first allocation:
  `hook.choose_window()`, or `CGREUSE_WINDOW`), each allocation a physical allocation of its own;
  freed addresses are used again. Address-space reservations (PyTorch's expandable segments, NCCL's buffers) are ranges of the
  window too, and every page mapped into one is an allocation. The hook records every kernel
  binary the process loads and every NCCL call made while a stream is captured, and, as NCCL's
  tuner plugin, the algorithm and protocol NCCL picks for each of those collectives.
- SAVE writes the captured graph node for node, with the memory it names: state by name (no
  bytes; the program restores it, for example from a checkpoint), constants by content, the
  capture's pool and the workspaces its owner declares as scratch, the kernel binaries by hash,
  and each NCCL call (one placeholder per launch unit). Device memory outside the window that a
  kernel names (a global of a loaded module, such as the scalars 1 and 0 that Transformer Engine's
  NVFP4 GEMMs read) is copied into the archive, and the kernel's argument names the copy instead.
- LOAD, in a process that allocates in the other window, maps that memory at the archived
  addresses: its own state a second time (an alias) or moved there, constants with their bytes,
  scratch fresh. Then it rebuilds the graph unchanged and issues the NCCL calls again on its own
  communicators, where the hook makes NCCL pick what it picked at SAVE. Before each replay it
  writes the RNG seed and offset where the kernels read them.
- Before LOAD maps anything, it checks everything it will need: the state's names and sizes, the
  generators and process groups the graph uses, every file (size and CRC-32), and the memory it
  will map. A problem is a refusal, which all ranks agree on.
- An archive can be kept in a shared graph cache. Reading one runs no code from it: its files are
  plain data (JSON followed by the raw bytes it refers to, `python/cgreuse/codec.py`), never
  pickle. LOAD reads only directories and files that the job's user owns and no one else can
  write (`python/cgreuse/files.py`). SAVE creates them readable by their owner only, whatever the
  umask: an archive holds the graph's memory, the input batch of the capture among it.

## Requirements

- Linux, NVIDIA GPUs with CUDA's virtual memory management, PyTorch with CUDA.
- To build: a C++17 compiler and CUDA's headers (both are in the PyTorch containers).
- NCCL's tuner plugin interface v4 (NCCL 2.24 to 2.27) or v5 (2.28 to 2.30).
- Validated with PyTorch 2.13, CUDA 13.3, NCCL 2.30.7 and Transformer Engine 2.20 on GB300
  (aarch64).

## Install

Build the package once, in the environment the jobs run in (the extension is built against its
PyTorch), and install it there:

    pip wheel --no-build-isolation --no-deps -w <dir> ./cgreuse
    pip install --no-deps <dir>/cgreuse-*.whl

The wheel holds the Python package, the runtime extension (`cgreuse._runtime`), the hook
(`cgreuse/libcgreuse_hook.so`) and their C++ sources (`cgreuse/csrc`). The hook and the extension
are each built with the digest of their sources: every process that preloads the hook checks it
against the sources of the package it imports (`hook.require()`), and `cgreuse.ext()` checks the
extension the same way. A hook or an extension built from other sources, or without the digest,
is refused.

In a source tree, for development, `cgreuse.build_hook(path)` compiles the hook with the digest,
and `cgreuse.ext()` builds the extension on first use into `CGREUSE_EXT_DIR`, again whenever its
sources change:

    CGREUSE_EXT_DIR=<dir> PYTHONPATH=python \
        python -c "import cgreuse; cgreuse.build_hook('libcgreuse_hook.so'); cgreuse.ext()"

Build both once per job, without the hook preloaded and with the extension in a directory that all
ranks share; the ranks then only load them.

## Use

Every process preloads the hook: `LD_PRELOAD=<package>/libcgreuse_hook.so`, where `<package>` is
the installed package's directory. It interposes `dlsym`, `cuGetProcAddress` and NCCL's
functions, so it has to be preloaded; a library loaded later comes too late in symbol lookup.

The Python API (`python/cgreuse/__init__.py`):

- `save(...)` writes a captured `torch.cuda.CUDAGraph(keep_graph=True)` with the memory it names,
  its NCCL calls and its RNG records (`capture_rng()`, taken at the end of the capture) into an
  archive directory. LOAD advances only the generators of the records, so SAVE refuses a graph
  that draws from a generator without a record of the increment a replay moves it by (the
  generators are given as `generators`, by default the default CUDA generator): its random
  numbers would repeat at every replay.
- `check(...)` checks an archive against this process without mapping anything, and `load(...)`
  maps the archive's memory and rebuilds the graph; the result replays like the captured graph.
  As a test, `load(..., poison=0xff)` fills the memory it maps without contents with that byte
  instead of zeros (the declared workspaces get 0xff anyway; `poison=0` makes them zero). A
  deterministic LOAD that stays bit for bit equal to native shows that its steps read none of it
  before writing it. 0xff is NaN in bf16, fp16, fp32 and the FP8 formats, but not in FP4 E2M1
  (-6.0) or in integers.
- `generator_increments(...)` tells how far a replay of a captured graph moves each generator.
- `audit_start()` / `audit_stop()`: the eager-access audit (below).

## Environment

| variable | meaning |
|---|---|
| `CGREUSE_WINDOW` | 0 or 1: the window this process allocates in. A program can choose it itself before its first device allocation (`hook.choose_window()`); a set variable wins. |
| `CGREUSE_EXT_DIR` | the extension's build directory, in a source tree (an installed package has its own extension) |
| `CGREUSE_AUDIT=1` | after SAVE, the hook watches eager kernels, copies, memsets and NCCL calls for access to graph memory that a LOAD process would not restore (the eager-access audit) |
| `CGREUSE_NCCL_TUNER=0` | the hook does not offer itself as NCCL's tuner plugin; NCCL's choices are then not noted |
| `CGREUSE_NCCL_ENFORCE=0` | LOAD does not make NCCL pick the saved choices; it still reports where they differ |
| `CGREUSE_NCCL_TEST_PERTURB=1` | a test: NCCL would pick its second-best algorithm and protocol for every collective |
| `CGREUSE_DEBUG=1` / `2` | trace the substituted driver functions / every lookup; a backtrace on SIGSEGV |

## The archive

    <archive>/binaries/<hash>.bin          kernel binaries, shared by all ranks and SAVEs
    <archive>/<stage>                      a link to the published archive of the stage
    <archive>/<stage>.<tag>/               an archive: <tag> is the SAVE job's id and a random
                                           part; <stage>.<tag>.tmp while its ranks write it
        WINDOW                             the window the SAVE allocated in
        rank<r>/meta.json                  the program's description of the archive: its
                                           fingerprint, result structure and library memory
        rank<r>/library/<k>.bin            local library memory's bytes
        rank<r>/graph/
            graph.data.zst (or .zlib)      nodes, edges, allocations, state, RNG, communicators,
                                           and the size and CRC-32 of every other file
            content/<base>.bin             allocations restored by content
            derived/<k>.bin                bytes of derived state the program chose to restore
            audit_ranges.json, audit.json  what the audit watched and found

Publication: every rank writes its part into `<stage>.<tag>.tmp`. When every rank has finished,
the ranks agree, and rank 0 renames the directory to `<stage>.<tag>` and switches the link
`<stage>` to it in one rename. The archive the link named before is renamed to a hidden
`.<name>.<random>.deleted` and deleted in the background. An archive that some rank withdrew is
deleted instead of published. A LOAD reads the link once (rank 0, for every rank) and then only
that archive; once every rank has checked it, it reads none of its files again, so a newer archive
may replace it meanwhile.

Archive version 7: the graph file in `codec.py`'s format; windows of 8 TiB at 0x500000000000 and
0x580000000000, the library area at 0x600000000000. LOAD refuses other versions.

## Limits

- A shared graph cache can be left with: the `<stage>.<tag>.tmp` directory of a SAVE that died
  before publishing, the hidden `.….deleted` directory of a deletion that a job's exit cut short,
  and the earlier archive when two jobs switch the link at the same instant. LOAD never reads
  them, and the next job that publishes there deletes those older than a day. The kernel binaries
  in `binaries/` are never deleted, since any archive may name them.
- Only the archive directory and what is in it are checked: whoever can write a directory above it
  can put another directory of the same user's in its place.
- Expandable segments work, each page an allocation. A storage that spans pages is aliased only
  when every page holds it at the same offsets in both processes; otherwise it moves, with every
  storage that shares a page with it.
- Graph nodes: kernels, copies between device memory, memsets, empty nodes, and NCCL launch units
  (whose own event and host nodes are made again at LOAD).
- Library buffers made through the driver: HybridEP's are placed in a library area while its
  constructor runs, and LOAD runs the constructor again so they land there again. DeepEP, NVSHMEM
  and symmetric memory are not supported; nor is any library whose constructor is not wrapped.
- Stale words: SAVE takes every word of the graph's kernel arguments as a name of memory (the
  stale-slot rules of `stale.py` apply to the audit only). A word that an earlier launch on the
  host left in an unused slot can make SAVE keep, and the audit watch, a block the graph never
  reads. Such a block is saved or mapped for nothing; a deterministic LOAD that stays bit for bit
  equal to native with 0xff poison shows that the graph does not read it.
- Indirect pointers: memory reached only through pointers stored in device memory is built only if
  it is named state or in an allocation that SAVE's scan found. SAVE reports the window addresses
  stored in the memory it saves, by what they point into, and warns about those whose target LOAD
  does not build with its bytes: a pointer into a declared workspace reads 0xff, and one outside
  the archive faults.
- Device memory outside the window: a range of this GPU that a kernel argument names (a global of
  a loaded module) is copied into the archive, up to 1 MiB (`FOREIGN_MAX`); the graph must only
  read it, as it reads constants. Other addresses outside the window that kernel arguments name
  are only reported (host memory, other GPUs' memory, larger ranges): such a word can be stale. A
  copy, memset or NCCL call that names memory outside the window fails the SAVE: LOAD would issue
  it on that address, which is not that memory in the LOAD process.
- Other GPUs' memory mapped into the window (NCCL maps its peers' buffers into its reservations,
  which are window ranges) is never part of the archive: no kernel but NCCL's uses it, and NCCL's
  calls are issued again at LOAD. A kernel argument word that names it is a stale word and is
  reported with the kernel; a copy, memset or NCCL buffer that names it fails the SAVE.
- Workspaces, buffers that every replay writes before reading them, are not saved: their owner
  declares them (`save(workspaces=...)`). Every other live block of an allocation saved by
  content is saved, whatever its size, up to `CONTENT_MAX` (1 GiB) per allocation; beyond it the
  SAVE fails, naming the allocation's state and blocks. LOAD fills the workspaces with 0xff, NaN
  in the float formats, so that a wrong declaration shows in the first step; in FP4 or integer
  data it does not. Check a new configuration once with `load(..., poison=0xff)`, in
  deterministic mode against native: this is evidence for the steps it runs, not a proof.
- SAVE's other limits are module constants in `python/cgreuse/__init__.py`: `DERIVED_MAX` (64 MiB
  per derived storage), `FOREIGN_MAX` (1 MiB per range outside the window), and LOAD's
  `MEMORY_MARGIN` (1 GiB of device memory left free).

## Files

- `csrc/hook.cpp`: the preloaded hook. It interposes `dlsym` and `cuGetProcAddress` (by the
  pointer the driver returns, since callers ask with old versions), the allocation, reservation,
  mapping and module-load functions, and NCCL's collective, point-to-point, group and PreMulSum
  calls. It is NCCL's tuner plugin (`ncclTunerPlugin_v5` for NCCL 2.28 to 2.30,
  `ncclTunerPlugin_v4` for 2.24 to 2.27): it sets `NCCL_TUNER_PLUGIN` to its own path when loaded,
  unless that names another plugin (an empty value names none), and `cgr_nccl_tuner_inits` says
  whether NCCL took it. With `CGREUSE_AUDIT=1` it also wraps the driver's launch, copy and memset
  entry points, matched by name at any version they are asked for, and leaves out the stale words
  of argument structs launch by launch (the rules of `python/cgreuse/stale.py`). The `cgr_*`
  functions expose the allocations, map or alias memory in the other window, return the recorded
  binaries, issue NCCL units again (`cgr_nccl_issue`) and run the audit.
- `csrc/cgreuse_abi.h`: the NCCL records that the hook and the extension share.
- `csrc/runtime.cpp`: the PyTorch extension (`cgreuse._runtime`). `describe` turns a captured graph
  into plain data (NCCL units as placeholders, with NCCL's choices and the kernels' launch shapes),
  `Graph` rebuilds and instantiates it and reports NCCL's choices (`nccl_report`), `capture_id` /
  `rng_capture_info` read the generators' capture state, `generator_increments` reads how far a
  replay of a captured graph moves each generator, `rebind_storage` moves a storage, and
  `tensor_at` makes a tensor over raw memory.
- `python/cgreuse/`: the API above and the archive format (`__init__.py`), the hook's ctypes
  bindings (`hook.py`), the data format of the archive's files (`codec.py`), the rules for reading
  and writing them (`files.py`) and the stale-word rules (`stale.py`). `save()` runs in steps:
  what the graph names (`_GraphWords`: every word of its kernels' arguments, copies, memsets and
  NCCL buffers), the copies of memory outside the window, the window's allocations the archive
  holds and how LOAD builds each (`_GraphMemory`: why each is there, the state in it, the spans
  saved by content, the declared workspaces, the audit's ranges), then the files.
- `setup.py`, `pyproject.toml`: the package (see Install).

## Tests

Without a GPU (Megatron-LM's unit suite runs both, `tests/unit_tests/test_cgreuse.py`):

    python tests/codec_test.py      # the archive's data format
    python tests/files_test.py      # owner and permission checks of the archive's files

On GPUs, with a hook built from this tree preloaded (`LD_PRELOAD=<dir>/libcgreuse_hook.so`) and
`PYTHONPATH=python`; each test but the expandable-segments probe fails (a nonzero exit, on every
rank) when a check does not hold:

| test | GPUs | what it checks |
|---|---|---|
| `torchrun --nproc_per_node=1 tests/r0_alias.py` | 1+ | one physical allocation used through two virtual ranges, bit for bit (no hook needed) |
| `CGREUSE_WINDOW=0 python tests/r1_single_gpu.py save <dir>`, then `CGREUSE_WINDOW=1 python tests/r1_single_gpu.py load <dir> [--shift]` | 1 | a training step SAVEd in one process and LOADed in another, bit for bit (run it with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` too) |
| `CGREUSE_WINDOW=0 torchrun --nproc_per_node=4 tests/r2_multi_gpu.py save <dir>`, then with `CGREUSE_WINDOW=1 ... load <dir>` | 4 | tensor, data and expert parallelism: NCCL calls issued again at LOAD, with NCCL's choices enforced |
| `CGREUSE_WINDOW=0 CGREUSE_AUDIT=1 python tests/audit_probe.py` | 1 | the audit sees PyTorch's kernels, copies, cuBLAS and NCCL calls (every byte of their buffers) |
| `python tests/stale_test.py` | 0 | the hook's stale-word rules agree with `stale.py` |
| `python tests/expandable_probe.py` | 1 | what PyTorch's expandable segments reserve and map on this stack (a report) |
| `python tests/rng_test.py` | 1 | SAVE refuses a graph that draws from a generator without an RNG record of its increment: one besides those given, or one given without its record |
| `python tests/foreign_test.py build`, then `save <dir>` and `load <dir>` | 1 | a module global that a captured kernel reads, which the LOAD process does not set; SAVE refuses a graph that copies from it |
| `CGREUSE_WINDOW=0 python tests/window_test.py` | 1 | freed addresses of the window are used again: more allocations of 1 GiB, one at a time, than the window holds |
