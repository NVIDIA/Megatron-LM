# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""cgreuse: a CUDA graph captured in one process, replayed in another without capturing it again.

SAVE, in the process that captured the graph (allocating in window w):
    rng = cgreuse.capture_rng(generators, stream)   # at the end of the capture, still inside it
    cgreuse.save(path, graph, state=..., io=..., pool=..., rng=rng, generators=generators)
LOAD, in a process allocating in the other window:
    g = cgreuse.load(path, state=...)
    g.tensor("x").copy_(batch); g.replay(); g.tensor("loss")

The graph is rebuilt node for node and keeps its addresses. LOAD maps memory at those addresses in
the other window: a second mapping of its own tensors for the state (parameters, gradients,
optimizer state), fresh memory holding the saved bytes for the rest of what the graph reads from
outside its pool (constants), and fresh memory for the graph's pool (scratch). The one exception
to the addresses: a kernel argument that names device memory outside the window (a global of a
loaded module) names a copy that SAVE puts in the archive, above its window's allocations.

NCCL calls made while capturing are kept as launch units: LOAD issues them again on its own
communicators, matched to the archive's by process group (comm_registry()).

Archive layout:
    graph.data.zst      nodes, edges, allocations, state / io / RNG / communicator records, and
                        the size and CRC-32 of every other file (codec.py's format, compressed;
                        .zlib without the zstandard module)
    content/<base>.bin  the bytes of allocations restored by content
    derived/<k>.bin     the bytes of derived state LOAD may restore (save(derived=...))
    binaries/<hash>.bin the kernels' binaries

check() verifies, before anything is mapped, everything LOAD will read or need: the state, the
generators and process groups the graph uses, the files (size and CRC-32), the memory it will map.
A problem there is a refusal, not a failure halfway through a LOAD.

Reading an archive runs no code from it (no pickle), and LOAD reads only directories and files
that this process's user owns and no one else can write (files.py); SAVE makes its directories and
files readable by their owner only, whatever the umask.
"""

import bisect
import collections
import importlib.util
import json
import os
import time
import zlib

import numpy as np
import torch

from . import codec, hook
from .files import create_file, make_dirs, owned_dir, read_owned, write_file  # noqa: F401

ARCHIVE_VERSION = 7  # the graph file in codec.py's format
# SAVE: an allocation that would save more bytes than CONTENT_MAX by content fails the SAVE (every
# live block of it is saved, but for the workspaces its owner declares). Derived state larger than
# DERIVED_MAX keeps no bytes. Device memory outside the window that a kernel names is copied into
# the archive up to FOREIGN_MAX bytes per range.
CONTENT_MAX = 1 << 30
DERIVED_MAX = 64 << 20
FOREIGN_MAX = 1 << 20
# LOAD: the device memory it must leave free after mapping, or it refuses.
MEMORY_MARGIN = 1 << 30
_TUNED = (0, 1, 2, 3, 4)  # the collectives NCCL tunes on more than one rank: all-reduce, broadcast,
# reduce, all-gather, reduce-scatter (cgreuse_abi.h)
_GRANULARITY = 2 << 20  # the hook maps memory in the other window in units of 2 MiB (kGran)
_DEVICE_MEMORY = 2  # CU_MEMORYTYPE_DEVICE
_PEER_MEMORY = -2  # (in reports) another GPU's device memory, mapped in this process
_C = None


# A kernel node's function attributes and launch attributes are in the graph file once per value,
# in tables, and each kernel node names its entries: the same few values repeat for every node (on
# Qwen3-8B's graph of 29k kernel nodes, the file then reads three times as fast, and is half the
# size compressed).
_ATTR_TABLES = ("func_attrs", "node_attrs")


def _write_graph(path, meta):
    """graph.data.zst (zstandard) or graph.data.zlib: kernel arguments repeat a lot (one layer's
    kernels again for every layer), so the graph compresses about 20 times."""
    tables = {k: {} for k in _ATTR_TABLES}
    nodes = []
    for n in meta["nodes"]:
        if n["kind"] == "kernel":
            n = dict(n)
            for k, table in tables.items():
                n[k] = table.setdefault(tuple(n[k].items()), len(table))
        nodes.append(n)
    blob = codec.encode(
        dict(meta, nodes=nodes, attr_tables={k: [dict(v) for v in t] for k, t in tables.items()})
    )
    try:
        import zstandard

        name = "graph.data.zst"
        data = zstandard.ZstdCompressor(level=3, threads=-1, write_checksum=True).compress(blob)
    except ImportError:
        name, data = "graph.data.zlib", zlib.compress(blob, 6)
    tmp = os.path.join(path, f"{name}.{os.getpid()}.tmp")
    write_file(tmp, data)
    os.replace(tmp, os.path.join(path, name))
    return len(blob), len(data)


# What this process read of the last archive: (its path, its graph), and the bytes of its files
# that check() verified, by (path, file, size, CRC-32). An archive does not change once complete
# (Megatron's never do: each SAVE writes a new directory), so check() reads the graph file and
# every file LOAD needs, and load() uses them and reads nothing of the archive again: once all
# ranks have checked it, the archive may go (replaced by a newer one). save() and load() forget
# them.
_last_graph = (None, None)
_verified = {}


def _read_graph(path):
    global _last_graph
    key = os.path.abspath(path)
    if _last_graph[0] == key:
        return _last_graph[1]
    for name in ("graph.data.zst", "graph.data.zlib"):
        file = os.path.join(path, name)
        if not os.path.exists(file):
            continue
        data = read_owned(file)
        if name.endswith(".zst"):
            import zstandard

            data = zstandard.ZstdDecompressor().decompress(data)
        else:
            data = zlib.decompress(data)
        meta = codec.decode(data)
        tables = meta.pop("attr_tables")
        for n in meta["nodes"]:
            if n["kind"] == "kernel":
                for k in _ATTR_TABLES:
                    n[k] = tables[k][n[k]]  # shared by the nodes, read only
        _last_graph = (key, meta)
        return meta
    raise FileNotFoundError(f"cgreuse: no graph file in {path}")


def _forget(path):
    """Drop what this process read of the archive at `path`."""
    global _last_graph
    key = os.path.abspath(path)
    if _last_graph[0] == key:
        _last_graph = (None, None)
    for k in [k for k in _verified if k[0] == key]:
        del _verified[k]


def _checked_file(path, rel, want, label="file"):
    """(bytes, None) of file `rel` of the archive at `path` if it has the size and CRC-32 `want`
    (and its owner and permissions, read_owned()), else (None, a problem)."""
    key = (os.path.abspath(path), rel) + tuple(want or ())
    if key in _verified:
        return _verified[key], None
    try:
        data = read_owned(os.path.join(path, rel))
    except OSError as e:
        return None, f"{label} {rel}: {e.strerror or e}"
    if want is None:
        return None, f"{label} {rel}: the archive has no size and CRC for it"
    if len(data) != want[0] or _crc(data) != want[1]:
        return None, (
            f"{label} {rel} is damaged: {len(data)} bytes, CRC {_crc(data):08x}; the "
            f"archive says {want[0]} bytes, CRC {want[1]:08x}"
        )
    _verified[key] = data
    return data, None


def _archive_file(path, rel, want):
    """The bytes of file `rel` of the archive at `path`, as check() verified them."""
    data, problem = _checked_file(path, rel, want)
    if problem:
        raise RuntimeError(f"cgreuse: {problem}")
    return data


def build_hook(path, flags=()):
    """Build libcgreuse_hook.so at `path` from csrc/hook.cpp, with the digest of its sources, which
    hook.require() checks in every process that preloads it. Run it before the job's processes
    start (they preload the library), without the hook preloaded. flags: more g++ flags. (The
    installed package has its own, which setup.py builds with this.)"""
    import subprocess

    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    tmp = f"{path}.{os.getpid()}.tmp"
    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            *flags,
            f"-DCGREUSE_SOURCES={hook.sources_digest()}",
            "-o",
            tmp,
            os.path.join(hook.CSRC, "hook.cpp"),
            f"-I{cuda}/include",
            "-ldl",
        ],
        check=True,
    )
    os.replace(tmp, path)
    return path


def ext():
    """The runtime extension (csrc/runtime.cpp): the installed package's own, which setup.py
    builds; in a source tree, built on first use into CGREUSE_EXT_DIR (one build for all ranks of
    a job). Either way it must have been built from this package's sources (their digest)."""
    global _C
    if _C is None:
        want = hook.sources_digest(hook.EXT_SOURCES)
        if importlib.util.find_spec(f"{__name__}._runtime") is not None:
            from . import _runtime as C
        else:
            from torch.utils.cpp_extension import load

            cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
            build = os.environ.get("CGREUSE_EXT_DIR")
            if build:
                os.makedirs(build, exist_ok=True)
            C = load(
                name="cgreuse_runtime",
                sources=[os.path.join(hook.CSRC, "runtime.cpp")],
                with_cuda=True,
                extra_cflags=["-O2", f"-DCGREUSE_SOURCES={want}"],
                extra_ldflags=[f"-L{cuda}/lib64/stubs", "-lcuda"],
                build_directory=build,
                verbose=False,
            )  # (a new digest is a new flag: cgreuse_abi.h rebuilds it too)
        if C.sources != want:
            raise RuntimeError(
                f"cgreuse: the runtime extension {C.__file__} was built from other "
                f"sources ({C.sources or 'without their digest'}) than this "
                f"package's ({want}); build the package again"
            )
        _C = C
    return _C


def device_bytes(address, n):
    """The `n` bytes of device memory at `address`."""
    return ext().tensor_at(address, [n], [1], torch.uint8).cpu().numpy().tobytes()


def comm_registry():
    """{ncclComm_t handle: {"group", "ranks"}} for the NCCL communicators this process has made,
    one per process group on the current device; groups are named as torch.distributed names them
    (in creation order, the same in every process that creates them in the same order)."""
    import torch.distributed as dist
    from torch.distributed import distributed_c10d as c10d

    if not dist.is_initialized():
        return {}
    dev = torch.device("cuda", torch.cuda.current_device())
    out = {}
    for pg, name in c10d._world.pg_names.items():
        if pg not in c10d._world.pg_map:
            continue
        try:
            ptr = int(pg._get_backend(dev)._comm_ptr())
        except Exception:  # noqa: BLE001 - not NCCL, or its communicator not made yet
            continue
        if ptr:
            out[ptr] = {
                "group": str(name),
                "ranks": [int(r) for r in dist.get_process_group_ranks(pg)],
            }
    return out


def connect(group_names):
    """Make the NCCL communicators of the named process groups (a collective per group; every
    member must call this with the same names)."""
    from torch.distributed import distributed_c10d as c10d

    by_name = {
        str(name): pg for pg, name in c10d._world.pg_names.items() if pg in c10d._world.pg_map
    }
    dev = torch.device("cuda", torch.cuda.current_device())
    for name in sorted(group_names):
        by_name[name]._get_backend(dev).eager_connect_single_device(dev)
    torch.cuda.synchronize()


def _group_problems(saved):
    """What keeps the archive's NCCL calls (its communicators, `saved`) from being issued again
    here: a process group they name that this process lacks, or has with other ranks. Makes no
    communicator."""
    import torch.distributed as dist
    from torch.distributed import distributed_c10d as c10d

    wanted = {info["group"]: info["ranks"] for info in saved.values()}
    if not wanted:
        return []
    if not dist.is_initialized():
        return [f"the graph's NCCL calls use process groups {sorted(wanted)}; there are none here"]
    have = {
        str(name): [int(r) for r in dist.get_process_group_ranks(pg)]
        for pg, name in c10d._world.pg_names.items()
        if pg in c10d._world.pg_map
    }
    out = []
    for group, ranks in sorted(wanted.items()):
        if group not in have:
            out.append(f"no process group {group!r} here")
        elif have[group] != ranks:
            out.append(
                f"process group {group!r} has ranks {have[group]}, the archive's had {ranks}"
            )
    return out


def _live_comms(saved):
    """The archive's communicator handles -> this process's, by process group."""
    live = {info["group"]: (ptr, info) for ptr, info in comm_registry().items()}
    missing = sorted({info["group"] for info in saved.values()} - set(live))
    if missing:
        connect(missing)
        live = {info["group"]: (ptr, info) for ptr, info in comm_registry().items()}
    out = {}
    for ptr, info in saved.items():
        if info["group"] not in live:
            raise RuntimeError(f"cgreuse: no process group {info['group']!r} in this process")
        new, now = live[info["group"]]
        if now["ranks"] != info["ranks"]:
            raise RuntimeError(
                f"cgreuse: process group {info['group']!r} has ranks {now['ranks']}, "
                f"the archive's had {info['ranks']}"
            )
        out[int(ptr)] = int(new)
    return out


def _storages(state):
    """{name: (address, nbytes, storage)} of the CUDA storages behind `state` (name -> tensor or
    torch.UntypedStorage); a storage reached under several names keeps the first."""
    out, seen = {}, set()
    for name, x in state.items():
        st = x.untyped_storage() if isinstance(x, torch.Tensor) else x
        if st.device.type != "cuda":
            continue
        ptr, n = int(st.data_ptr()), int(st.nbytes())
        if ptr and n and ptr not in seen:
            seen.add(ptr)
            out[name] = (ptr, n, st)
    return out


def _as_bytes(storage):
    """A uint8 tensor over the whole of `storage`."""
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)


def _extent(sizes, strides, itemsize):
    """Bytes from a tensor's first element to past its last."""
    return (sum((n - 1) * st for n, st in zip(sizes, strides) if n > 0) + 1) * itemsize


def _within(ranges):
    """A test whether an address lies in one of `ranges` ([(start, end)], disjoint)."""
    ranges = sorted(ranges)
    starts = [a for a, _ in ranges]

    def test(p):
        k = bisect.bisect_right(starts, p) - 1
        return k >= 0 and p < ranges[k][1]

    return test


def _crc(data, crc=0):
    return zlib.crc32(data, crc) & 0xFFFFFFFF


def _merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        elif a < b:
            out.append((a, b))
    return out


def _subtract(spans, cut):
    """`spans` minus `cut` (both lists of [a, b))."""
    cut = _merge(cut)
    out = []
    for a, b in _merge(spans):
        for c, d in cut:
            if d <= a or c >= b:
                continue
            if c > a:
                out.append((a, c))
            a = max(a, d)
            if a >= b:
                break
        if a < b:
            out.append((a, b))
    return out


def capture_rng(generators, stream):
    """Call at the end of the captured code, while `stream` is still being captured: the RNG
    records (for save(rng=...)) of the named CUDA generators (torch.Generator) the capture used.
    Each holds the addresses where the captured kernels read the seed and the offset, and how far
    a replay moves the offset; PyTorch forgets the latter when the capture ends."""
    C = ext()
    cid = C.capture_id(stream.cuda_stream if hasattr(stream, "cuda_stream") else int(stream))
    if not cid:
        raise RuntimeError("cgreuse: capture_rng() outside a capture")
    names = list(generators)
    infos = C.rng_capture_info([generators[n] for n in names], cid)
    return [
        {"name": n, "seed": i[0], "offset": i[1], "increment": int(i[2])}
        for n, i in zip(names, infos)
        if i is not None and i[2]
    ]


def generator_increments(graph, generators):
    """({name: increment}, others): how far a replay of `graph` (a captured torch.cuda.CUDAGraph)
    moves the offset of each of the named `generators` ({name: torch.Generator}; 0: the graph
    draws nothing from it), and from how many other generators it draws. PyTorch registers the
    default generator and those the caller registers, and from 2.14 on every generator the
    captured kernels draw from. LOAD advances only the generators of the RNG records, so save()
    refuses a graph whose draws a record does not cover: they would repeat at every replay."""
    named, others = ext().generator_increments(graph, list(generators.values()))
    return dict(zip(generators, (int(x) for x in named))), int(others)


def _generators(generators) -> dict:
    """{name: torch.Generator}: `generators`, by default the default CUDA generator as "default"."""
    if generators is None:
        return {"default": torch.cuda.default_generators[torch.cuda.current_device()]}
    return dict(generators)


# ---------------------------------------------------------------- SAVE
def save(
    path,
    graph,
    *,
    state,
    io,
    pool,
    rng=(),
    generators=None,
    binaries=None,
    derived=(),
    others=None,
    workspaces=None,
):
    """Write `graph` (a torch.cuda.CUDAGraph captured with keep_graph=True) to the new directory
    `path`, and return a summary.

    state: name -> tensor or storage the LOAD process has too, under the same name; LOAD maps its
        own memory there (a second mapping, or moved; nothing of it is saved).
    others: name -> tensor or storage of the caller's that holds none of the graph's data, though
        it may share an allocation with memory the graph uses: state that a LOAD process has where
        it keeps it (an optimizer's moments, made at its first step). Unless the graph names it,
        its block counts as free: not saved, and no reason to move state instead of aliasing it.
    io: name -> tensor read or written around replays (inputs, outputs); LOAD's tensor(name).
    pool: bases of the allocations made while capturing (scratch: LOAD maps them without content).
    rng: capture_rng()'s records.
    generators: name -> torch.Generator, those given to capture_rng() (default: the default CUDA
        generator, as "default"). LOAD advances only the generators of the records, so a graph is
        refused before anything is written unless `rng` holds one record, of the increment the
        graph moves it by, for each generator it draws from: the others' random numbers would
        repeat at every replay.
    workspaces: name -> tensor or storage that its owner declares a workspace: every replay writes
        it before reading it (Megatron-FSDP's parameter buckets, which each use fills with an
        all-gather). Its blocks are not saved, whatever their size, and LOAD fills them with 0xff,
        so that a wrong declaration gives NaN instead of plausible numbers.
    binaries: a directory for the kernel binaries, by hash, that several archives may share (the
        ranks of a job); default: <path>/binaries.
    derived: names in `state` that no checkpoint restores (caches, counters). Their bytes are saved
        too (those up to DERIVED_MAX), so that LOAD can restore the ones the caller decides are
        caches warmup built (load(restore=...)).
    """
    rng = list(rng)
    generators = _generators(generators)
    names = [r["name"] for r in rng]
    unknown = sorted({n for n in names if n not in generators or names.count(n) > 1})
    if unknown:
        raise ValueError(f"cgreuse: RNG records of generators unknown or named twice: {unknown}")
    drawn, others = generator_increments(graph, generators)
    recorded = {r["name"]: r["increment"] for r in rng}
    uncovered = sorted(n for n, k in drawn.items() if k and recorded.get(n) != k)
    if others or uncovered:
        raise RuntimeError(
            f"cgreuse: the graph draws from {others} generators besides {sorted(generators)}, and "
            f"from {uncovered} without an RNG record of its increment (capture_rng() at the end "
            "of the capture); LOAD would not advance them, so their random numbers would repeat "
            "at every replay"
        )
    hook.require()
    if hook.other_window_mappings():
        # Moved state of a LOAD lives in the other window: a new graph would name both windows,
        # which a later LOAD cannot build. Capture and save in a fresh process.
        raise RuntimeError("cgreuse: this process LOADed an archive; it cannot save a new one")
    if os.path.exists(path):
        raise FileExistsError(f"cgreuse: {path} exists; save() writes a new directory")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    w = hook.window()
    allocs = hook.allocations()
    if not allocs:
        raise RuntimeError(
            f"cgreuse: nothing is allocated in window {w}; PyTorch's memory did not "
            "come through the hook"
        )
    desc = ext().describe(graph.raw_cuda_graph())
    nodes = desc["nodes"]
    mem = _GraphMemory(allocs, w)
    words = _GraphWords(nodes, *hook.window_range(w), mem)
    copies, outside_window = words.copy_outside(mem.copy_base)  # changes kernel arguments
    outside_window.update(words.peer_report(mem))
    io_rec = mem.add_graph_memory(words, io, rng, pool)
    state_rec = mem.add_state(state, others, workspaces)
    _refuse_other_devices(mem, words)
    audit_ranges = mem.lay_out(io, rng)
    comms = _comms(nodes)

    _forget(path)
    make_dirs(os.path.join(path, "content"))
    files = {}  # relative path -> (size, CRC-32): what check() verifies before a LOAD
    table, sizes, content_bytes, stored = mem.write_content(path, files, copies, words.window)
    derived_files = _write_derived(path, files, mem, state_rec, derived)
    binaries = binaries or os.path.join(path, "binaries")
    binary_files = _write_binaries(binaries, desc["binaries"])
    meta = {
        "version": ARCHIVE_VERSION,
        "window": w,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "nodes": nodes,
        "edges": desc["edges"],
        "allocations": table,
        "state": state_rec,
        "io": io_rec,
        "rng": rng,
        "binaries": sorted(desc["binaries"]),
        "binaries_dir": os.path.relpath(binaries, path),
        "comms": comms,
        "derived": derived_files,
        "library_words": words.library,
        "files": files,
        "binary_files": binary_files,
        "used_blocks": sorted(mem.used_blocks),
    }
    graph_bytes = _write_graph(path, meta)
    write_file(
        os.path.join(path, "audit_ranges.json"),  # for audit_start()
        json.dumps(audit_ranges).encode(),
    )

    entries = mem.entries.values()
    stored_where, stored_unrestored = mem.stored_report(stored)
    unsaved = [s for i, (_, s) in enumerate(allocs) if i not in mem.entries]
    mib = lambda n: round(n / 2**20, 1)  # noqa: E731
    return {
        "nodes": dict(collections.Counter(n["kind"] for n in nodes)),
        "nccl_calls": sum(len(n["calls"]) for n in nodes if n["kind"] == "nccl"),
        "edges": len(desc["edges"]),
        "edge_kinds (from_port, to_port, type)": {
            str(k): c for k, c in collections.Counter(e[2:] for e in desc["edges"]).items()
        },
        "allocations": {k: {"count": c, "MiB": mib(b)} for k, (c, b) in sizes.items()},
        "state_storages": len(state_rec),
        "derived_saved": sorted(derived_files),
        "allocations_left_out": {"count": len(unsaved), "MiB": mib(sum(unsaved))},
        "window_words_outside_allocations": words.outside_allocations,
        "library_words": len(words.library),
        "library_area_words_outside_library_memory": words.library_area - len(words.library),
        "addresses_outside_window": outside_window,
        "binaries": {
            "count": len(desc["binaries"]),
            "MiB": mib(sum(size for size, _ in binary_files.values())),
        },
        "content_MiB": mib(content_bytes),
        "workspaces_MiB": mib(sum(b - a for e in entries for a, b in e["workspaces"])),
        # others= in the archive's allocations, not saved
        "others_left_out_MiB": mib(
            sum(
                hi - lo
                for i in mem.entries
                for lo, hi, a, z, _ in mem.blocks.get(i, [])
                if (a, z) in mem.left
            )
        ),
        "graph_words_in_free_blocks": sum(e["free_words"] for e in entries),
        # window addresses stored in saved memory, by what they point into, and the first of those
        # LOAD does not build with their bytes
        "stored_words": stored_where,
        "stored_words_unrestored": stored_unrestored,
        "unnamed_live_MiB": mib(sum(e["unnamed_live"] for e in entries)),
        "nccl_choices": sum(len(n.get("choices", ())) for n in nodes if n["kind"] == "nccl"),
        # Units with a collective NCCL tunes (on more than one rank) but no choice noted: LOAD
        # cannot make NCCL pick as SAVE did (the tuner was not active).
        "nccl_units_without_choices": sum(
            1
            for n in nodes
            if n["kind"] == "nccl"
            and not n.get("choices")
            and any(
                c["count"] > 0 and c["kind"] in _TUNED and len(comms[c["comm"]]["ranks"]) > 1
                for c in n["calls"]
            )
        ),
        "nccl_tuner_active": hook.nccl_tuner_inits() > 0,
        "audit_ranges": len(audit_ranges),
        "graph_file": {
            "MiB": round(graph_bytes[1] / 2**20, 2),
            "uncompressed_MiB": round(graph_bytes[0] / 2**20, 1),
        },
        "rng": rng,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def _refuse_other_devices(mem, words):
    """Raises when an allocation the archive would hold is another GPU's memory, mapped in this
    process (NCCL maps its peers' buffers into reservations of the window): LOAD could not map it
    there. Names the allocations, their devices, why the archive holds them, and the nodes whose
    words name them."""
    entries = sorted(mem.entries.values(), key=lambda e: e["base"])
    here = torch.cuda.current_device()
    far = {
        start: ordinal
        for _, start, _, mtype, ordinal in ext().device_ranges([e["base"] for e in entries])
        if mtype == _DEVICE_MEMORY and ordinal != here
    }
    bad = [e for e in entries if e["base"] in far]
    if not bad:
        return
    out = []
    for e in bad[:4]:
        a, z = e["base"], e["base"] + e["size"]
        names = sorted(
            {
                (n.get("name") or n["kind"])[:60]
                for (n, _), c in zip(words.sources, words.chunks)
                if ((c >= a) & (c < z)).any()
            }
        )
        out.append(
            f"0x{a:x} ({e['size'] >> 20} MiB on GPU {far[a]}, {sorted(e['why'])}, named "
            f"by {names[:4]})"
        )
    raise RuntimeError(
        f"cgreuse: the graph names memory of another GPU, mapped in this process, "
        f"which LOAD cannot map: {'; '.join(out)}"
    )


class _GraphWords:
    """What the graph names directly: every 8-byte word of every kernel's parameters, and every
    copy, memset and NCCL buffer address. Sorted into the window's allocations, the window outside
    them, the library area, and the rest."""

    def __init__(self, nodes, lo, hi, memory):
        # chunks[i]: words of node and kernel parameter sources[i] (None: not a kernel's).
        self.chunks, self.sources = [], []
        for n in nodes:
            if n["kind"] == "kernel":
                params = n["params"] if n["params"] is not None else [n["arg_buffer"] or b""]
                for j, b in enumerate(params):
                    if len(b) >= 8:
                        self._add(np.frombuffer(b, dtype="<u8", count=len(b) // 8), n, j)
            elif n["kind"] == "memcpy":
                self._add(np.array([n["src"], n["dst"]], dtype=np.uint64), n)
            elif n["kind"] == "memset":
                self._add(np.array([n["dst"]], dtype=np.uint64), n)
            elif n["kind"] == "nccl":  # the buffers of the calls LOAD issues again
                for c in n["calls"]:
                    self._add(
                        np.array(
                            [c["sendbuff"], c["recvbuff"], c.get("premul_scalar_ptr", 0)],
                            dtype=np.uint64,
                        ),
                        n,
                    )
        self.flat = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.uint64)
        words = np.unique(self.flat)
        self.window = (lo, hi)
        inside = (words >= lo) & (words < hi)
        # Words in the window's allocations: (allocation index, word).
        held = words[inside]
        idx = np.searchsorted(memory.bases, held, side="right") - 1
        hit = (idx >= 0) & (held < memory.ends[np.maximum(idx, 0)])
        # Words in other GPUs' memory mapped here (NCCL's peer buffers) are none of the graph's
        # memory: stale bytes in unused argument slots (PyTorch's reductions and sorts leave
        # them), since no kernel but NCCL's uses that memory. Reported (peer_report()).
        far = np.isin(idx, np.array(sorted(memory.peer), dtype=idx.dtype)) & hit
        self.in_allocations = list(zip(idx[hit & ~far].tolist(), held[hit & ~far].tolist()))
        self.peer_words = {int(x): int(i) for i, x in zip(idx[far].tolist(), held[far].tolist())}
        self.outside_allocations = int((~hit).sum())
        # Addresses of the memory that library constructors made, in the library area: LOAD has
        # the replayed constructors make it again at the same addresses (it checks that they did).
        # A word in the area outside that memory is no address of it (two packed 32-bit values
        # can look like one, 0x600000006000 on Qwen3-8B): counted, not required.
        in_lib = (words >= hook.LIBRARY_BASE) & (words < hook.LIBRARY_BASE + hook.LIBRARY_SIZE)
        live = _within((b, b + n) for b, n, _ in hook.library_ranges())
        area = words[in_lib].tolist()
        self.library_area = len(area)
        self.library = sorted(x for x in area if live(x))
        self.elsewhere = words[~inside & ~in_lib & (words >= 1 << 16)].tolist()

    def _add(self, words, node, param=None):
        self.chunks.append(words)
        self.sources.append((node, param))

    def peer_report(self, memory):
        """{range: its size, its GPU, the kernels whose arguments name it} of the other GPUs'
        memory that the graph's words name. A copy, memset or NCCL call naming it would use it:
        raises."""
        report = {}
        if not self.peer_words:
            return report
        targets = np.array(sorted(self.peer_words), dtype=np.uint64)
        for (n, j), c in zip(self.sources, self.chunks):
            if not np.isin(c, targets).any():
                continue
            if n["kind"] != "kernel":
                raise RuntimeError(
                    f"cgreuse: a {n['kind']} node of the graph uses memory of "
                    "another GPU mapped in this process, which LOAD cannot map"
                )
            for x in c[np.isin(c, targets)].tolist():
                i = self.peer_words[int(x)]
                base, size = memory.allocs[i]
                r = report.setdefault(
                    f"0x{base:x}",
                    {
                        "size": size,
                        "memory_type": _PEER_MEMORY,
                        "device": memory.peer[i],
                        "kernels": set(),
                    },
                )
                r["kernels"].add(n.get("name", n["kind"])[:80])
        for r in report.values():
            r["kernels"] = sorted(r["kernels"])
        return report

    def copy_outside(self, copy_base):
        """Device memory outside the window that kernels name: the globals of loaded modules.
        (Transformer Engine keeps cuBLAS's scalars 1 and 0, the beta of its NVFP4 GEMMs, in its
        library's constant memory, which its first NVFP4 GEMM sets; a LOAD process runs none
        before the graph, and may have loaded the library elsewhere.) The archive holds a copy of
        each such range, up to FOREIGN_MAX bytes, at copy_base and above, and the kernels' words
        point at the copy, which LOAD maps like any memory restored by content: the graph must
        only read such memory, as it reads constants. Other addresses outside the window that
        kernels name (host memory, another GPU's memory mapped here, larger ranges) are only
        reported: a stale word in an unused argument slot can land anywhere. A copy, memset or
        NCCL call that names memory outside the window would use it in the LOAD process, where
        it is not this memory: raises. Returns ({range start: (its size, its copy's offset from
        copy_base)}, {range: what names it, and where its copy is})."""
        here = torch.cuda.current_device()
        found = {
            v: (start, size, _PEER_MEMORY if mtype == _DEVICE_MEMORY and ordinal != here else mtype)
            for v, start, size, mtype, ordinal in ext().device_ranges(self.elsewhere)
        }
        copies, report = {}, {}
        if not found:
            return copies, report
        targets = np.array(list(found), dtype=np.uint64)
        owner = np.repeat(np.arange(len(self.chunks)), [len(c) for c in self.chunks])
        for i in np.unique(owner[np.isin(self.flat, targets)]).tolist():
            n, j = self.sources[i]
            if n["kind"] != "kernel":
                v = next(int(x) for x in self.chunks[i] if int(x) in found)
                raise RuntimeError(
                    f"cgreuse: a {n['kind']} node of the graph uses memory outside the window "
                    f"(0x{v:x}, in a range of {found[v][1]} bytes of memory type {found[v][2]}), "
                    "which LOAD cannot rebuild"
                )
            q = self.chunks[i].copy()
            for k in np.flatnonzero(np.isin(q, targets)).tolist():
                v = int(q[k])
                start, size, mtype = found[v]
                r = report.setdefault(
                    f"0x{start:x}", {"size": size, "memory_type": mtype, "kernels": set()}
                )
                r["kernels"].add(n.get("name", n["kind"])[:80])
                if mtype != _DEVICE_MEMORY or size > FOREIGN_MAX:
                    continue  # reported only (a stale word in an unused slot can land anywhere)
                if start not in copies:  # at the same offset modulo 256: the same alignment
                    end = max((at + s for s, at in copies.values()), default=0)
                    copies[start] = (size, -(-end // 256) * 256 + start % 256)
                q[k] = copy_base + copies[start][1] + v - start
                r["copy"] = f"0x{copy_base + copies[start][1]:x}"
            # the kernel's argument names the copies
            old = n["params"][j] if n["params"] is not None else n["arg_buffer"]
            new = q.tobytes() + old[q.size * 8 :]
            if n["params"] is not None:
                n["params"][j] = new
            else:
                n["arg_buffer"] = new
        for r in report.values():
            r["kernels"] = sorted(r["kernels"])
        return copies, report


class _GraphMemory:
    """The window's allocations that the archive holds, why, and how LOAD builds each: an entry per
    allocation, which becomes its record in the graph file."""

    def __init__(self, allocs, window):
        self.allocs, self.window = allocs, window  # [(base, size)] of the window, by address
        self.bases = np.array([b for b, _ in allocs], dtype=np.uint64)
        self.ends = np.array([b + s for b, s in allocs], dtype=np.uint64)
        # The copies of memory outside the window go above the window's allocations.
        self.copy_base = -(-int(self.ends.max()) // _GRANULARITY) * _GRANULARITY
        # PyTorch's blocks: {allocation index: sorted [(lo, hi, block start, block end, free)]}.
        self.blocks = _allocator_blocks(self.bases, self.ends)
        self._block_starts = {i: [x[0] for x in bl] for i, bl in self.blocks.items()}
        self.entries = {}  # allocation index -> its entry
        self.used_blocks = set()  # (start, end) of the live blocks the graph uses
        self.pool = set()  # bases of the capture's allocations
        self.left = set()  # (start, end) of the blocks of others= that the graph does not use
        self.work_ptrs = set()  # addresses of the declared workspaces
        self.free_blocks = {}  # allocation index -> [(lo, hi)] of its free (and left out) blocks
        # Other GPUs' memory mapped into the window: NCCL maps its peers' buffers into its own
        # reservations, which the hook places in the window. No part of the archive (_GraphWords).
        here = torch.cuda.current_device()
        far = {
            v: ordinal
            for v, _, _, mtype, ordinal in ext().device_ranges([b for b, _ in allocs])
            if mtype == _DEVICE_MEMORY and ordinal != here
        }
        self.peer = {i: far[b] for i, (b, _) in enumerate(allocs) if b in far}

    def holder(self, p):
        """The index of the allocation that holds address `p`, or None."""
        i = int(np.searchsorted(self.bases, np.uint64(p), side="right")) - 1
        return i if i >= 0 and p < int(self.ends[i]) else None

    def _need(self, p, what):
        if self.holder(p) is None:
            raise RuntimeError(
                f"cgreuse: {what} at 0x{p:x} is not in window {self.window}'s " "allocations"
            )

    def _overlapping(self, a, z):
        """Indices of the allocations that overlap [a, z)."""
        i = max(int(np.searchsorted(self.bases, np.uint64(a), side="right")) - 1, 0)
        while i < len(self.allocs) and self.allocs[i][0] < z:
            if self.allocs[i][0] + self.allocs[i][1] > a:
                yield i
            i += 1

    def _entry(self, i, why):
        e = self.entries.get(i)
        if e is None:
            base, size = self.allocs[i]
            e = self.entries[i] = {
                "base": base,
                "size": size,
                "state": [],
                "why": set(),
                "words": [],
                "mixed": False,
                "unnamed_live": 0,
            }
        e["why"].add(why)
        return e

    def _add_range(self, a, z, why):
        """An address range the graph uses joins the archive with every allocation of the live
        PyTorch blocks it lies in: a block can span several allocations (the pages of an
        expandable segment). Those blocks are what the graph uses (used_blocks)."""
        for p in (a, z - 1):
            i = self.holder(p)
            k = bisect.bisect_right(self._block_starts.get(i, []), p) - 1
            if i is not None and k >= 0:
                lo, hi, start, end, free = self.blocks[i][k]
                if p < hi and not free:
                    self.used_blocks.add((start, end))
                    a, z = min(a, start), max(z, end)
        for i in self._overlapping(a, z):
            self._entry(i, why)

    def add_graph_memory(self, words, io, rng, pool):
        """The allocations the graph names (its words, its inputs and outputs, its generators'
        seeds and offsets) and the capture's pool. Returns the records of io."""
        for i, x in words.in_allocations:
            self._entry(i, "graph")["words"].append(x)
            self._add_range(x, x + 1, "graph")
        io_rec = {}
        for name, t in io.items():
            p = t.data_ptr()
            self._need(p, f"tensor {name!r}")
            self._add_range(
                p, p + (_extent(t.shape, t.stride(), t.element_size()) if t.numel() else 1), "io"
            )
            io_rec[name] = {
                "address": p,
                "sizes": list(t.shape),
                "strides": list(t.stride()),
                "dtype": str(t.dtype).removeprefix("torch."),
            }
        for r in rng:
            for k in ("seed", "offset"):
                self._need(r[k], f"RNG {k} of {r['name']}")
                self._add_range(r[k], r[k] + 8, "rng")
        # The capture's pool is the graph's working memory: all of it is kept (as scratch), whether
        # or not the graph's arguments name an address in it. Its blocks are free once the capture
        # ends, though the graph still uses them, and one can span several pages.
        self.pool = set(pool)
        for b in self.pool:
            i = self.holder(b)
            if i is not None and i not in self.peer:
                self._entry(i, "pool")
        return io_rec

    def add_state(self, state, others, workspaces):
        """The named storages in the window's allocations. Every allocation that holds named state
        is part of the archive, whether or not the scan found an address in it (a pointer stored
        in device memory, a TMA descriptor): LOAD aliases those it can, and leaves the others
        unmapped, so that an access to them faults. A storage can span several allocations (the
        pages of an expandable segment): it is state in each of them, with its offset from that
        allocation's base (negative when it starts before). Returns the state's records."""
        storages = _storages(state)
        state_rec = {}
        by_alloc = collections.defaultdict(list)
        for name, (ptr, n, _) in storages.items():
            i = self.holder(ptr)
            if i is None:
                continue
            state_rec[name] = {
                "allocation": self.allocs[i][0],
                "offset": ptr - self.allocs[i][0],
                "nbytes": n,
            }
            for j in self._overlapping(ptr, ptr + n):
                by_alloc[j].append((ptr, n, name))
                if j not in self.entries:
                    self._entry(j, "unreferenced state")
        # Blocks of the caller's other storages (others=) that the graph does not name hold none of
        # its data: they count as free, like the allocator's free blocks.
        state_ptrs = {p for p, _, _ in storages.values()}
        other_ptrs = {p for p, _, _ in _storages(others or {}).values()} - state_ptrs
        self.work_ptrs = {p for p, _, _ in _storages(workspaces or {}).values()} - state_ptrs
        self.left = {
            (a, z)
            for bl in self.blocks.values()
            for _, _, a, z, f in bl
            if not f and a in other_ptrs and (a, z) not in self.used_blocks
        }
        self.free_blocks = {
            i: [(lo, hi) for lo, hi, a, z, f in bl if f or (a, z) in self.left]
            for i, bl in self.blocks.items()
        }
        for i, items in by_alloc.items():
            e = self.entries[i]
            e["why"].add("state")
            items.sort()
            spans = [(p, p + n) for p, n, _ in items]
            starts = [a for a, _ in spans]

            def named(a, z):  # whether [a, z) overlaps a named storage (they are disjoint)
                k = bisect.bisect_left(starts, z) - 1
                return k >= 0 and spans[k][1] > a

            # Mixed: the graph names an address outside the named storages, or the allocation
            # holds a live block that no name holds (a tensor warmup made, an input buffer). The
            # graph can reach such a block through a pointer stored in memory, which the scan does
            # not see, and an alias would show this process's bytes there. So a mixed
            # allocation's other bytes are saved, and LOAD moves its state instead of aliasing it.
            stray = [x for x in e["words"] if not named(x, x + 1)]
            unnamed = [
                (lo, hi)
                for lo, hi, a, z, f in self.blocks.get(i, [])
                if not f and (a, z) not in self.left and not named(a, z)
            ]
            e["mixed"] = bool(stray or unnamed)
            e["unnamed_live"] = sum(hi - lo for lo, hi in unnamed)
            e["state"] = [
                {"name": name, "offset": p - e["base"], "nbytes": n} for p, n, name in items
            ]
        for e in self.entries.values():
            e["kind"] = (
                "state" if e["state"] else "scratch" if e["base"] in self.pool else "content"
            )
            e["saved"] = e["kind"] == "content" or (e["kind"] == "state" and e["mixed"])
        return state_rec

    def lay_out(self, io, rng):
        """For each allocation of the archive: the spans saved by content, the declared workspaces
        (scratch), and the ranges the audit watches. Returns the audit's ranges; raises when an
        allocation would save more than CONTENT_MAX bytes."""
        io_spans = [
            (t.data_ptr(), t.data_ptr() + _extent(t.shape, t.stride(), t.element_size()))
            for t in io.values()
            if t.numel()
        ]
        rng_spans = [(r[k], r[k] + 8) for r in rng for k in ("seed", "offset")]
        named_spans = [
            (e["base"] + x["offset"], e["base"] + x["offset"] + x["nbytes"])
            for e in self.entries.values()
            for x in e["state"]
        ]
        audit_ranges = []
        for i, e in self.entries.items():
            whole = [(e["base"], e["base"] + e["size"])]
            bl = self.blocks.get(i)
            free = self.free_blocks.get(i, [])
            own = [
                (e["base"] + x["offset"], e["base"] + x["offset"] + x["nbytes"]) for x in e["state"]
            ]
            # Saved: every live block, not only those the scan found, so that a block the graph
            # reaches through a pointer stored in another block keeps its bytes (saving only the
            # found blocks would leave it mapped but zero, which reads wrong data without a fault).
            # Free blocks are no valid target and are left out (with the blocks of others=), and so
            # are the named storages of a mixed state allocation (LOAD moves this process's own
            # bytes there) and the declared workspaces (LOAD fills them with 0xff). A large block
            # is saved like any other: only its owner can tell that every replay writes it before
            # reading it. Not PyTorch's: saved whole.
            work = [
                (lo, hi)
                for lo, hi, a, z, f in (bl or [])
                if not f and (a, z) not in self.left and a in self.work_ptrs
            ]
            e["workspaces"] = _subtract(work, own) if e["saved"] else []
            e["spans"] = _subtract(whole, free + e["workspaces"] + (own if e["mixed"] else []))
            e["saved_bytes"] = sum(b - a for a, b in e["spans"]) if e["saved"] else 0
            # The audit watches the graph's part of an allocation PyTorch shares with other
            # tensors: the blocks the graph uses; the allocator reuses the others for eager
            # tensors. The capture's pool is watched whole: its free blocks are the graph's
            # intermediates, which the graph keeps using after PyTorch has freed their tensors.
            # Outside the pool, free blocks are left out, as from the content: no tensor owns them,
            # and eager temporaries in them are the allocator's ordinary reuse. (The graph names one
            # when it kept a pointer to memory freed after the capture: on the DeepSeek-V4 proxy,
            # cuBLAS GEMMs name a 512-byte block that the optimizer's grad-norm temporaries reuse.
            # Such an allocation is mixed, so LOAD gives the graph fresh pages there; SAVE's summary
            # counts these words.) Allocations that are not PyTorch's count whole.
            used = _merge(x[:2] for x in bl if (x[2], x[3]) in self.used_blocks) if bl else whole
            if e["kind"] == "scratch":
                watched, free = whole, []
            else:
                watched = used if e["kind"] == "content" or e["mixed"] else []
            e["free_words"] = sum(1 for x in e["words"] for a, b in free if a <= x < b)
            for a, b in _subtract(watched, io_spans + rng_spans + named_spans + free):
                audit_ranges.append((a, b, f"{e['kind']} 0x{e['base']:x}+0x{a - e['base']:x}"))
            if e["saved_bytes"] > CONTENT_MAX:
                names = [(x["name"][-60:], x["offset"], x["nbytes"] >> 20) for x in e["state"]][:4]
                stray = (
                    [x - e["base"] for x in e["words"] if not any(a <= x < b for a, b in own)]
                    if e["mixed"]
                    else []
                )
                raise RuntimeError(
                    f"cgreuse: allocation 0x{e['base']:x} ({e['size'] >> 20} MiB, "
                    f"{sorted(e['why'])}): {e['saved_bytes'] >> 20} MiB would be saved by content, "
                    f"over CONTENT_MAX. Named state in it (name, offset, MiB): {names}; graph "
                    f"addresses outside it at offsets {[hex(o) for o in sorted(stray)[:6]]} "
                    f"({len(stray)} in all); allocator blocks "
                    f"{[(hex(a - e['base']), (b - a) >> 20) for a, b in used][:6]}. A buffer that "
                    "every replay writes before reading it is not saved once its owner declares "
                    "it (save(workspaces=...))"
                )
        return audit_ranges

    def write_content(self, path, files, copies, window):
        """content/<base>.bin of every allocation saved by content (its saved spans, one after the
        other), and of the copies of memory outside the window. Returns the allocations' records,
        the count and size of each kind, the bytes saved, and the window addresses stored in the
        saved bytes."""
        table, sizes, content_bytes = [], collections.defaultdict(lambda: [0, 0]), 0
        stored = set()
        for e in sorted(self.entries.values(), key=lambda e: e["base"]):
            rec = _record(e)
            if e["saved"]:
                crc = 0
                with create_file(os.path.join(path, rec["file"])) as f:
                    for a, b in e["spans"]:
                        data = device_bytes(a, b - a)
                        crc = _crc(data, crc)
                        f.write(data)
                        stored.update(_window_words(data, a, *window))
                files[rec["file"]] = (e["saved_bytes"], crc)
                content_bytes += e["saved_bytes"]
            kind = e["kind"] + (" (mixed)" if e["mixed"] else "")
            sizes[kind][0] += 1
            sizes[kind][1] += e["size"]
            table.append(rec)
        if copies:  # memory restored by content, like the rest
            spans = sorted((at, size, start) for start, (size, at) in copies.items())
            end = spans[-1][0] + spans[-1][1]
            e = {
                "base": self.copy_base,
                "size": -(-end // _GRANULARITY) * _GRANULARITY,
                "kind": "content",
                "state": [],
                "mixed": False,
                "why": {"outside the window"},
                "unnamed_live": 0,
                "workspaces": [],
                "saved": True,
                "spans": [
                    (self.copy_base + at, self.copy_base + at + size) for at, size, _ in spans
                ],
            }
            rec = _record(e)
            data = b"".join(device_bytes(start, size) for _, size, start in spans)
            write_file(os.path.join(path, rec["file"]), data)
            files[rec["file"]] = (len(data), _crc(data))
            content_bytes += len(data)
            sizes["content"][0] += 1
            sizes["content"][1] += rec["size"]
            table.append(rec)
        return table, sizes, content_bytes, stored

    def stored_report(self, stored):
        """Pointers stored in saved memory: the graph can follow one to memory that no kernel
        argument names. LOAD builds what such a word points into with the right bytes when SAVE
        saved it or it is state; a declared workspace reads 0xff at LOAD (NaN in the float
        formats), memory outside the archive faults. Returns their
        count by what they point into (a word can also be data), and the first six of those LOAD
        does not build with their bytes."""
        where = collections.Counter()
        unrestored = []
        for p in sorted(stored):
            i = self.holder(p)
            e = self.entries.get(i) if i is not None else None
            if e is None:
                kind = "unallocated" if i is None else "not in the archive"
            elif any(a <= p < b for a, b in e["workspaces"]):
                kind = "workspace"
            elif e["kind"] != "scratch" and any(a <= p < b for a, b in self.free_blocks.get(i, ())):
                kind = "free"
            else:
                kind = "built"
            where[kind] += 1
            if kind in ("workspace", "not in the archive") and len(unrestored) < 6:
                unrestored.append((hex(p), kind))
        return dict(where), unrestored


def _record(e):
    """An allocation's record in the graph file (offsets from its base)."""
    rec = {
        "base": e["base"],
        "size": e["size"],
        "kind": e["kind"],
        "state": e["state"],
        "mixed": e["mixed"],
        "why": sorted(e["why"]),
        "unnamed_live": e["unnamed_live"],
        "referenced": bool(e["why"] & {"graph", "io", "rng", "pool", "outside the window"}),
        "workspaces": [(a - e["base"], b - a) for a, b in e["workspaces"]],
    }
    if e["saved"]:
        # The saved blocks, one after the other; "spans" says where each goes.
        rec["spans"] = [(a - e["base"], b - a) for a, b in e["spans"]]
        rec["file"] = f"content/{e['base']:x}.bin"
    return rec


def _window_words(data, address, lo, hi):
    """The 8-byte words of `data` (the bytes at `address`) that are addresses in [lo, hi)."""
    k = (-address) % 8
    if len(data) - k < 8:
        return []
    q = np.frombuffer(data, dtype="<u8", offset=k, count=(len(data) - k) // 8)
    return np.unique(q[(q >= lo) & (q < hi)]).tolist()


def _allocator_blocks(bases, ends):
    """PyTorch's blocks in the window's allocations: {allocation index: sorted [(start, end, block
    start, block end, free)]}, the part of each block that lies in that allocation. A PyTorch
    segment is one allocation, except an expandable segment: each of its pages is an allocation of
    its own, and a block can span several."""
    out = collections.defaultdict(list)
    n = len(bases)
    for seg in torch.cuda.memory_snapshot():
        at = int(seg["address"])
        for b in seg["blocks"]:
            a = int(b.get("address", at))
            z = a + int(b["size"])
            at = z
            i = int(np.searchsorted(bases, np.uint64(a), side="right")) - 1
            if i < 0 or a >= int(ends[i]):  # starts outside the allocations: from the next one on
                i += 1
            while 0 <= i < n and int(bases[i]) < z:
                lo, hi = max(a, int(bases[i])), min(z, int(ends[i]))
                if lo < hi:
                    out[i].append((lo, hi, a, z, b.get("state") == "inactive"))
                i += 1
    for v in out.values():
        v.sort()
    return out


def _write_derived(path, files, memory, state_rec, derived):
    """derived/<k>.bin: the bytes of derived state, for load(restore=...), and derived/index.json
    for keep_derived(). Only storages up to DERIVED_MAX, in allocations the graph names."""
    out = {}
    make_dirs(os.path.join(path, "derived"))
    named = {e["base"] for e in memory.entries.values() if e["why"] & {"graph", "io", "rng"}}
    for k, name in enumerate(sorted(set(derived) & set(state_rec))):
        rec = state_rec[name]
        if rec["nbytes"] > DERIVED_MAX or rec["allocation"] not in named:
            continue
        out[name] = f"derived/{k}.bin"
        data = device_bytes(rec["allocation"] + rec["offset"], rec["nbytes"])
        files[out[name]] = (len(data), _crc(data))
        write_file(os.path.join(path, out[name]), data)
    write_file(os.path.join(path, "derived", "index.json"), json.dumps(out).encode())
    return out


def _write_binaries(binaries, images):
    """The kernel binaries into `binaries` (shared by the ranks of a job); {hash: (size,
    CRC-32)}."""
    make_dirs(binaries)
    out = {}
    for h, data in images.items():
        dst = os.path.join(binaries, f"{h:016x}.bin")
        out[h] = (len(data), _crc(data))
        try:
            with open(dst, "rb") as f:
                if f.read() == data:
                    continue  # another rank or job wrote it (a damaged one is written again)
        except OSError:  # not there, or another rank's rename hides it for a moment (NFS)
            pass
        tmp = f"{dst}.{os.urandom(6).hex()}.tmp"  # one per writer: ranks and jobs share binaries/
        write_file(tmp, data)
        os.replace(tmp, dst)  # same name, same bytes: whichever rank's rename wins
    return out


def _comms(nodes):
    """The communicators of the launch units, by process group."""
    used = {c["comm"] for n in nodes if n["kind"] == "nccl" for c in n["calls"]}
    registry = comm_registry()
    unknown = sorted(hex(c) for c in used if c not in registry)
    if unknown:
        raise RuntimeError(f"cgreuse: NCCL communicators {unknown} belong to no process group")
    return {c: registry[c] for c in used}


# ---------------------------------------------------------------- LOAD
def _compare(saved, rebuilt):
    """Differences between the saved graph and the rebuilt one, read back from the driver."""
    out = []
    if len(saved["nodes"]) != len(rebuilt["nodes"]):
        out.append(f"{len(rebuilt['nodes'])} nodes, saved {len(saved['nodes'])}")
    for i, (a, b) in enumerate(zip(saved["nodes"], rebuilt["nodes"])):
        if a["kind"] == "nccl":  # made again on this process's communicators
            continue
        for k, v in a.items():
            w = b.get(k)
            if v == w:
                continue
            what = f"node {i} ({a.get('name', a['kind'])[:60]}): {k}"
            if isinstance(v, dict) and isinstance(w, dict):
                keys = sorted(x for x in set(v) | set(w) if v.get(x) != w.get(x))
                what += f" differ at {keys}"
            elif isinstance(v, list) and isinstance(w, list):
                what += f" differ at {[j for j, (x, y) in enumerate(zip(v, w)) if x != y]}"
            out.append(what)
    a, b = collections.Counter(map(tuple, saved["edges"])), collections.Counter(
        map(tuple, rebuilt["edges"])
    )
    if a != b:
        out.append(
            "edges (from, to, from_port, to_port, type) only saved: "
            f"{sorted((a - b).elements())[:6]}"
            f"; only rebuilt: {sorted((b - a).elements())[:6]}; {sum((a - b).values())} and "
            f"{sum((b - a).values())} in all"
        )
    return out


def _referenced(meta):
    """[(start, end)] of the allocations of an archive whose addresses the graph names (directly,
    as an input or output, or as RNG state)."""
    return [(e["base"], e["base"] + e["size"]) for e in meta["allocations"] if e["referenced"]]


class Loaded:
    """A graph LOADed from an archive."""

    def __init__(
        self, graph, meta, seconds, generators, placed, mismatches=None, mapped=(), moved=()
    ):
        self.graph, self.meta, self.seconds, self.mismatches = graph, meta, seconds, mismatches
        self.placed = placed  # how the state was placed: {"aliased": [...], "moved": [...]}
        # NCCL's choices when the units were issued again, and units whose kernels differ from
        # the saved ones (another channel or thread count: another summation order).
        self.nccl = graph.nccl_report
        self._mapped, self._moved = list(mapped), set(moved)
        self._rng = []
        for r in meta["rng"]:
            if r["name"] not in generators:
                raise RuntimeError(
                    f"cgreuse: the graph uses generator {r['name']!r}; this process "
                    f"has {sorted(generators)}"
                )
            self._rng.append(
                (
                    generators[r["name"]],
                    r["increment"],
                    ext().tensor_at(r["seed"], [1], [1], torch.int64),
                    ext().tensor_at(r["offset"], [1], [1], torch.int64),
                )
            )

    def tensor(self, name):
        """The io tensor `name`, at the address the graph uses."""
        rec = self.meta["io"][name]
        return ext().tensor_at(
            rec["address"], rec["sizes"], rec["strides"], getattr(torch, rec["dtype"])
        )

    def archived_ranges(self):
        """See archived_ranges()."""
        return _referenced(self.meta)

    def replay(self):
        """Run the graph on the current stream."""
        # What PyTorch does before replaying a graph with RNG kernels: each generator's seed and
        # offset go where the kernels read them, then its offset moves past the graph's draws.
        for gen, increment, seed_t, offset_t in self._rng:
            seed, offset = gen.initial_seed(), gen.get_offset()
            seed_t.fill_(seed - (1 << 64) if seed >= 1 << 63 else seed)
            offset_t.fill_(offset)
            gen.set_offset(offset + increment)
        self.graph.launch(torch.cuda.current_stream().cuda_stream)

    def release(self, keep_io=False):
        """Give this LOAD's memory back: the graph, and the memory mapped for it, except the moved
        state, which this process's storages now use. Before any replay (the LOAD is given up)
        nothing else is in use. After replays (the caller dropped the graph), keep_io also keeps
        every allocation an io tensor lies in: the caller may still hold results, static buffers
        and the tensors it put in its objects. Other tensors from tensor() are invalid
        afterwards."""
        torch.cuda.synchronize()
        self.graph, self._rng = None, []
        keep = set(self._moved)
        if keep_io:
            spans = [_io_span(rec) for rec in self.meta["io"].values()]
            keep |= {
                e["base"]
                for e in self.meta["allocations"]
                if any(a < e["base"] + e["size"] and e["base"] < z for a, z in spans)
            }
        for base in self._mapped:
            if base not in keep:
                hook.unmap(base)
        self._mapped = [base for base in self._mapped if base in keep]


def _io_span(rec):
    """(first byte, past the last byte) of the io tensor that `rec` records."""
    itemsize = getattr(torch, rec["dtype"]).itemsize
    return rec["address"], rec["address"] + _extent(rec["sizes"], rec["strides"], itemsize)


def _same_layout(e, live, force_move):
    """The base of this process's allocation that holds the archived state allocation `e`'s named
    storages at the same offsets, with the same size, or None. A storage that spans several
    allocations is checked by its part in `e`."""
    if e["mixed"] or force_move or any(s["name"] not in live for s in e["state"]):
        return None
    home = None
    for s in e["state"]:
        q = max(0, s["offset"])  # a byte of the storage inside this allocation
        addr = live[s["name"]][0] + q - s["offset"]
        h = hook.allocation_of(addr)
        if h is None or h[1] != e["size"] or addr - h[0] != q or (home is not None and h != home):
            return None
        home = h
    return home[0] if home else None


def _placement(meta, live, force_move=False):
    """How LOAD builds each allocation of the archive, decided without mapping anything: {base:
    ("map", None) | ("alias", source base) | ("move", None) | ("unmapped", None)}. Allocations
    without state are mapped fresh. Allocations that a storage spans together (the pages of an
    expandable segment) are placed alike, since a storage moves as a whole: aliased all if each
    has the same layout here, else moved all if the graph names any of them, else left unmapped
    (an access faults)."""
    out = {e["base"]: ("map", None) for e in meta["allocations"]}
    state = [e for e in meta["allocations"] if e["kind"] == "state"]
    parent = {e["base"]: e["base"] for e in state}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for e in state:
        for s in e["state"]:
            if s["name"] in first:
                parent[find(e["base"])] = find(first[s["name"]])
            else:
                first[s["name"]] = e["base"]
    groups = collections.defaultdict(list)
    for e in state:
        groups[find(e["base"])].append(e)
    for es in groups.values():
        src = {e["base"]: _same_layout(e, live, force_move) for e in es}
        if all(v is not None for v in src.values()):
            out.update({b: ("alias", v) for b, v in src.items()})
        elif any(e["referenced"] for e in es):
            out.update({e["base"]: ("move", None) for e in es})
        else:
            out.update({e["base"]: ("unmapped", None) for e in es})
    return out


def _moved_storages(meta, plan):
    """The names of the storages LOAD moves: every storage in a moved allocation (a page that a
    moved storage shares moves with it, and every storage in it, referenced by the graph or
    not)."""
    return sorted(
        {s["name"] for e in meta["allocations"] if plan[e["base"]][0] == "move" for s in e["state"]}
    )


def _problems(meta, live, path, *, generators, restore=(), library=True, force_move=False):
    """What keeps the archive `meta` (at `path`) from being LOADed in this process, whose state is
    `live` (_storages()), found before anything is mapped: its version and window, the generators
    its RNG records name and the process groups its NCCL calls use, the state's names and sizes,
    the files LOAD reads (size and CRC-32), the memory LOAD maps, and with `library` the library
    memory the graph names (after the constructors' replay)."""
    if meta["version"] != ARCHIVE_VERSION:
        return [f"archive version {meta['version']}, expected {ARCHIVE_VERSION}"]
    out = []
    w = hook.window()
    if meta["window"] == w:
        out.append(
            f"the archive was saved in window {w}; LOAD in the other one "
            f"(CGREUSE_WINDOW={1 - w})"
        )
    lacking = sorted({r["name"] for r in meta["rng"]} - set(generators))
    if lacking:
        out.append(
            f"the graph draws from generators {lacking}; this process has {sorted(generators)}"
        )
    out += _group_problems(meta["comms"])
    plan = _placement(meta, live, force_move)
    missing = sorted(set(_moved_storages(meta, plan)) - set(live))
    if missing:
        out.append(
            f"{len(missing)} state storages that LOAD would move are missing here, e.g. "
            f"{missing[:5]}"
        )
    resized = [
        (name, live[name][1], rec["nbytes"])
        for name, rec in meta["state"].items()
        if name in live and live[name][1] != rec["nbytes"]
    ]
    if resized:
        name, have, saved = resized[0]
        out.append(
            f"{len(resized)} state storages of another size, e.g. {name!r}: {have} bytes, "
            f"saved {saved}"
        )
    # Library memory the graph names must exist: the caller replayed the library constructors
    # (with library placement) before this.
    if library and meta["library_words"]:
        live_lib = _within((b, b + n) for b, n, _ in hook.library_ranges())
        lost = [x for x in meta["library_words"] if not live_lib(x)]
        if lost:
            out.append(
                f"the graph names {len(lost)} addresses of library memory this process "
                f"has not made (first 0x{lost[0]:x}); replay the library constructors "
                "with library placement first"
            )
    # Every file LOAD reads, whole and unchanged.
    unknown = sorted(set(restore) - set(meta["derived"]))
    if unknown:
        out.append(f"derived state to restore has no saved bytes: {unknown[:3]}")
    files, bins = meta["files"], meta["binary_files"]
    wanted = [e["file"] for e in meta["allocations"] if "file" in e]
    wanted += [meta["derived"][n] for n in restore if n in meta["derived"]]
    bad = [p for rel in wanted for p in [_checked_file(path, rel, files.get(rel))[1]] if p]
    bad += [
        p
        for h in meta["binaries"]
        for p in [
            _checked_file(
                path,
                os.path.join(meta["binaries_dir"], f"{h:016x}.bin"),
                bins.get(h),
                "kernel binary",
            )[1]
        ]
        if p
    ]
    if bad:
        out.append(f"{len(bad)} damaged or missing files, e.g. {bad[0]}")
    if out:
        return out
    # The memory LOAD maps fresh: scratch, constants, moved state (whose old copies are freed only
    # after the move).
    fresh = sum(e["size"] for e in meta["allocations"] if plan[e["base"]][0] in ("map", "move"))
    moved = sum(e["size"] for e in meta["allocations"] if plan[e["base"]][0] == "move")
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if fresh + MEMORY_MARGIN > free:
        out.append(
            f"LOAD would map {fresh / 2**30:.1f} GiB of new device memory (scratch, "
            f"constants, {moved / 2**30:.1f} GiB of moved state) and keep "
            f"{MEMORY_MARGIN / 2**30:.1f} GiB free; {free / 2**30:.1f} GiB are free"
        )
    return out


def archived_ranges(path):
    """[(start, end)] of the graph memory the archive at `path` holds: the allocations whose
    addresses the graph names (directly, as an input or output, or as RNG state)."""
    return _referenced(_read_graph(path))


def keep_derived(path, names):
    """Delete the saved bytes of the derived state LOAD will not restore: every derived storage of
    the archive at `path` except `names`. SAVE writes the bytes of every candidate, since only later
    does it know which stay constant; the others' bytes are dead weight (2.4 GB per rank on the
    DeepSeek-V4 proxy with MXFP8, of which LOAD restores one 4-byte scalar)."""
    with open(os.path.join(path, "derived", "index.json")) as f:
        files = json.load(f)
    for name, rel in files.items():
        if name not in names:
            try:
                os.remove(os.path.join(path, rel))
            except FileNotFoundError:
                pass


def check(path, *, state, generators=None, restore=(), library=True):
    """What keeps the archive at `path` from being LOADed in this process, found without mapping
    anything: [] when nothing does. It reads and verifies every file LOAD will read (load() then
    uses those bytes), checks that this process has the generators and process groups the graph
    uses, and that the memory LOAD maps fits, leaving MEMORY_MARGIN free. load() runs the same
    checks first and raises on any; with several ranks, run check() on each and let all agree
    before any calls load(). `state`, `generators` and `restore` as for load(). library=False
    leaves out the library memory the graph names, for a check before the library constructors
    are replayed."""
    hook.require()
    return _problems(
        _read_graph(path),
        _storages(state),
        path,
        generators=_generators(generators),
        restore=restore,
        library=library,
    )


def load(path, *, state, generators=None, verify=False, force_move=False, restore=(), poison=None):
    """LOAD the archive at `path`.

    state: name -> tensor or storage of this process, for every name the archive's state has.
        Where this process's storages sit in one allocation as the saved ones did (same offsets, an
        allocation of the same size) and the graph names nothing else in it, the allocation is
        mapped a second time at the archived address (aliased). Otherwise fresh memory is mapped
        there, the storages' current bytes are copied in, and the storages are moved there (every
        tensor on them follows).
    generators: name -> torch.Generator for the archive's RNG records (default: the default CUDA
        generator, as "default").
    verify: read the rebuilt graph back and list where it differs from the saved one.
    force_move: move all state, alias none (tests).
    restore: names of derived state whose saved bytes replace this process's (save(derived=...)).
    poison: a byte value (tests). The memory LOAD maps without contents (scratch, free blocks, the
        declared workspaces, the rest of moved state's allocations) is filled with it instead of
        being left zero (the workspaces: 0xff without it). A deterministic LOAD that stays bit for
        bit equal to native with poison shows that these steps do not read any of it before
        writing it. (0xff reads as NaN in bf16, fp16, fp32 and the FP8 formats, but not in FP4
        E2M1 or integers.)"""
    hook.require()
    C = ext()
    t0 = time.perf_counter()
    meta = _read_graph(path)
    live = _storages(state)
    generators = _generators(generators)
    problems = _problems(
        meta, live, path, generators=generators, restore=restore, force_move=force_move
    )
    if problems:
        raise RuntimeError("cgreuse: " + "; ".join(problems))
    files = meta["files"]

    t1 = time.perf_counter()
    plan = _placement(meta, live, force_move)
    placed = {"aliased": [], "moved": [], "left unmapped": []}
    mapped, moved_bases = [], []
    for e in meta["allocations"]:
        how, src = plan[e["base"]]
        if how == "alias":
            hook.alias(e["base"], src)
            mapped.append(e["base"])
            placed["aliased"].append(e["size"])
            continue
        if how == "unmapped":  # not worth moving: an access to it faults
            placed["left unmapped"].append(e["size"])
            continue
        hook.map(e["base"], e["size"])
        mapped.append(e["base"])
        dst = C.tensor_at(e["base"], [e["size"]], [1], torch.uint8)
        if poison is not None:
            dst.fill_(poison)
        if "file" in e:
            # The saved spans, one after the other in the file (none when every live block of the
            # allocation is a workspace); the rest of the allocation reads zero (or poison), the
            # declared workspaces 0xff: a graph that reads one before writing it gets NaN in the
            # float formats, which a first-step check sees.
            data = _archive_file(path, e["file"], files[e["file"]])
            if poison is None:
                dst.zero_()
                for off, n in e.get("workspaces", []):
                    dst[off : off + n].fill_(0xFF)
            if data:
                src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                at = 0
                for off, n in e["spans"]:
                    dst[off : off + n].copy_(src[at : at + n])
                    at += n
        if how == "move":
            placed["moved"].append(e["size"])
            moved_bases.append(e["base"])
    # Moved state: each storage's bytes go to its archived address, once (it may span several
    # allocations), and the storage follows.
    moves = []
    for name in _moved_storages(meta, plan):
        rec, st = meta["state"][name], live[name][2]
        dst = rec["allocation"] + rec["offset"]
        C.tensor_at(dst, [rec["nbytes"]], [1], torch.uint8).copy_(_as_bytes(st))
        moves.append((st, dst))
    if moves:
        torch.cuda.synchronize()
        for st, dst in moves:
            C.rebind_storage(_as_bytes(st), dst)
        torch.cuda.empty_cache()  # the old copies of moved storages
    for name in restore:
        rel = meta["derived"][name]
        data = _archive_file(path, rel, files[rel])
        _as_bytes(live[name][2]).copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
    # Every block the graph names is built whole (a block can span pages), or the first replay
    # would fault.
    for a, z in meta["used_blocks"]:
        hole = hook.unbuilt(a, z)
        if hole:
            raise RuntimeError(
                f"cgreuse: the graph names the block 0x{a:x}..0x{z:x}, but "
                f"0x{hole:x} in it is not mapped (an archive bug)"
            )
    t2 = time.perf_counter()
    bdir, bins = meta["binaries_dir"], meta["binary_files"]
    binaries = {
        h: _archive_file(path, os.path.join(bdir, f"{h:016x}.bin"), bins[h])
        for h in meta["binaries"]
    }
    _forget(path)
    t3 = time.perf_counter()
    comms = _live_comms(meta["comms"])
    graph = C.Graph(meta["nodes"], meta["edges"], binaries, comms)
    graph.upload(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    seconds = {
        "read_and_check": round(t1 - t0, 3),
        "map_and_place": round(t2 - t1, 3),
        "binaries": round(t3 - t2, 3),
        "build_graph": round(t4 - t3, 3),
    }
    mismatches = _compare(meta, C.describe(graph.handle, strict=False)) if verify else None
    summary = {k: {"count": len(v), "MiB": round(sum(v) / 2**20, 1)} for k, v in placed.items()}
    return Loaded(graph, meta, seconds, generators, summary, mismatches, mapped, moved_bases)


# ---------------------------------------------------------------- the audit
def audit_start(path):
    """Start the eager-access audit for the archive at `path` (after save()): from now on, the
    hook records every eager kernel argument, copy, memset or NCCL buffer that names graph memory
    the archive restores by content or leaves as scratch. Needs CGREUSE_AUDIT=1 at process start
    (False otherwise)."""
    global _audit_ranges
    with open(os.path.join(path, "audit_ranges.json")) as f:
        ranges = sorted((int(a), int(b), label) for a, b, label in json.load(f))
    if not hook.audit_start([(a, b) for a, b, _ in ranges]):
        return False
    _audit_ranges = ranges
    return True


def audit_stop():
    """Stop the audit; the hits: [{range, operation, count, first_address, argument, offset,
    grid, raw}] (raw: the argument's first 4 KiB at the first hit, hex). Words that a kernel never
    reads (stale bytes in PyTorch's and the multi-tensor kernels' argument structs) are not hits:
    the hook leaves them out launch by launch (stale.py has the rules)."""
    out = []
    for h in hook.audit_hits():
        a, b, label = _audit_ranges[h["range"]]
        out.append(
            {
                "range": label,
                "range_bytes": b - a,
                "operation": h["operation"],
                "count": h["count"],
                "first_address": hex(h["first"]),
                "argument": h["argument"],
                "offset": h["offset"],
                "grid": h["grid"],
                "raw": h["raw"].hex(),
            }
        )
    return out


_audit_ranges = []
