# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""ctypes bindings for libcgreuse_hook.so, which must be preloaded (LD_PRELOAD).

Without the hook every binding is None, and require() says so; with it, require() checks that it
was built from this package's sources, so every binding below exists. Only choose_window() is
called before require().
"""

import ctypes
import functools
import hashlib
import os

_lib = ctypes.CDLL(None)  # a preloaded library's symbols are in the global scope
_u64, _int = ctypes.c_uint64, ctypes.c_int
_p64, _pint = ctypes.POINTER(_u64), ctypes.POINTER(_int)


def _fn(name, restype, *argtypes):
    f = getattr(_lib, name, None)
    if f is not None:
        f.restype, f.argtypes = restype, list(argtypes)
    return f


_sources = _fn("cgr_sources", ctypes.c_char_p)
_window = _fn("cgr_window", _int)
_choose_window = _fn("cgr_choose_window", _int, _int)
_offer_tuner = _fn("cgr_offer_tuner", None)
_ready = _fn("cgr_ready", _int)
_window_base = _fn("cgr_window_base", _u64, _int)
_window_size = _fn("cgr_window_size", _u64)
_allocations = _fn("cgr_allocations", _int, _p64, _p64, _int)
_allocation_of = _fn("cgr_allocation_of", _int, _u64, _p64, _p64)
_alias = _fn("cgr_alias", _int, _u64, _u64)
_map = _fn("cgr_map", _int, _u64, _u64)
_unmap = _fn("cgr_unmap", _int, _u64)
_other_window_mappings = _fn("cgr_other_window_mappings", _int)
_unbuilt = _fn("cgr_unbuilt", _u64, _u64, _u64)
_nccl_tuner_inits = _fn("cgr_nccl_tuner_inits", _int)
_library_begin = _fn("cgr_library_begin", _int)
_library_end = _fn("cgr_library_end", None)
_library_ranges = _fn("cgr_library_ranges", _int, _p64, _p64, _pint, _int)
_audit_start = _fn("cgr_audit_start", _int, _p64, _int)
_audit_stop = _fn("cgr_audit_stop", _int)
_audit_hit = _fn(
    "cgr_audit_hit",
    _int,
    _int,
    _pint,
    _p64,
    _p64,
    ctypes.c_char_p,
    _int,
    _pint,
    _pint,
    ctypes.POINTER(ctypes.c_uint),
    ctypes.c_char_p,
    _int,
    _pint,
)
_audit_counts = _fn("cgr_audit_counts", None, _p64)
_stale_ranges = _fn(
    "cgr_stale_ranges",
    _int,
    ctypes.c_char_p,
    _int,
    ctypes.c_char_p,
    _u64,
    ctypes.c_uint,
    _u64,
    _u64,
    _p64,
    _int,
)

# The library area (hook.cpp kLibBase, kLibSize): where library constructors' memory goes.
LIBRARY_BASE, LIBRARY_SIZE = 0x600000000000, 2 << 40

# The C++ sources: in the package when it is installed (setup.py puts them there), else in the
# source tree, next to python/. The hook and the runtime extension are built with the digest of
# their sources, which require() and cgreuse.ext() check against these.
_HERE = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(_HERE, "csrc")
if not os.path.isdir(CSRC):
    CSRC = os.path.normpath(os.path.join(_HERE, "..", "..", "csrc"))
HOOK_SOURCES = ("hook.cpp", "cgreuse_abi.h")
EXT_SOURCES = ("runtime.cpp", "cgreuse_abi.h")


@functools.lru_cache(maxsize=None)
def sources_digest(names=HOOK_SOURCES):
    """The digest of this package's C++ sources `names` (the hook's by default)."""
    h = hashlib.sha256()
    for name in names:
        with open(os.path.join(CSRC, name), "rb") as f:
            h.update(name.encode() + b"\0" + f.read())
    return h.hexdigest()[:16]


def require():
    """Raise unless the hook is preloaded, built from this package's sources, a window is chosen
    and both windows are reserved."""
    if _window is None:
        raise RuntimeError("cgreuse: libcgreuse_hook.so is not preloaded (LD_PRELOAD)")
    built = (_sources() or b"").decode() if _sources is not None else ""
    if built != sources_digest():
        raise RuntimeError(
            f"cgreuse: the preloaded libcgreuse_hook.so was built from other "
            f"sources ({built or 'without their digest'}) than this package's "
            f"({sources_digest()}); preload the installed package's own hook, or "
            f"in a source tree one built with cgreuse.build_hook()"
        )
    if _window() < 0:
        raise RuntimeError(
            "cgreuse: no window was chosen before the process's first device "
            "allocation (choose_window(), or CGREUSE_WINDOW 0 or 1)"
        )
    if not _ready():
        raise RuntimeError("cgreuse: the hook could not reserve its address windows (see stderr)")


def choose_window(w):
    """Before the process's first device allocation: allocate in window `w` (CGREUSE_WINDOW, when
    set, wins), and offer the hook to NCCL as its tuner, before NCCL's first communicator. Returns
    the window in effect: -1 when an allocation came first, or the hook is not preloaded."""
    if _choose_window is None:
        return -1
    got = _choose_window(w)
    if got >= 0:
        _offer_tuner()
    return got


def window():
    """The window this process allocates in."""
    return _window()


def window_range(w):
    base = _window_base(w)
    return base, base + _window_size()


def allocations():
    """[(base, size)] of the active window, by address."""
    n = _allocations(None, None, 0)
    while True:
        bases, sizes = (_u64 * max(n, 1))(), (_u64 * max(n, 1))()
        m = _allocations(bases, sizes, n)
        if m <= n:
            return [(bases[i], sizes[i]) for i in range(m)]
        n = m


def allocation_of(ptr):
    """(base, size) of the active window's allocation that holds `ptr`, or None."""
    base, size = _u64(), _u64()
    return (base.value, size.value) if _allocation_of(ptr, base, size) else None


def alias(dst, src):
    """Map the allocation that starts at `src` a second time, at `dst` in the other window."""
    rc = _alias(dst, src)
    if rc:
        raise RuntimeError(f"cgreuse: cannot map allocation 0x{src:x} at 0x{dst:x} (code {rc})")


def map(dst, size):  # noqa: A001 (the hook's name)
    """Fresh memory at [dst, dst + size) in the other window."""
    rc = _map(dst, size)
    if rc:
        raise RuntimeError(f"cgreuse: cannot map {size} bytes at 0x{dst:x} (code {rc})")


def unmap(dst):
    rc = _unmap(dst)
    if rc:
        raise RuntimeError(f"cgreuse: nothing mapped at 0x{dst:x} (code {rc})")


def unbuilt(lo, hi):
    """The first address of [lo, hi) in the other window that this process has not mapped, or 0."""
    return _unbuilt(lo, hi)


def nccl_tuner_inits():
    """How many communicators NCCL handed to the hook as its tuner plugin (0: not loaded)."""
    return _nccl_tuner_inits()


def other_window_mappings():
    """How many ranges this process has mapped in the other window (nonzero after a LOAD)."""
    return _other_window_mappings()


class library_placement:
    """While this context is open, this thread's device allocations and reservations go to the
    library area, at a cursor only library constructors advance (NCCL's own calls excepted): a
    process that runs the same constructors in the same order gets the same addresses."""

    def __enter__(self):
        if _library_begin() != 0:
            raise RuntimeError(
                "cgreuse: library placement is not available (the hook could not "
                "reserve its library area)"
            )
        return self

    def __exit__(self, *exc):
        _library_end()
        return False


def library_ranges():
    """[(base, size, kind)] mapped in the library area: kind 0 a placed cuMemAlloc, 1 local
    memory a library mapped, 2 a peer's memory it imported."""
    n = _library_ranges(None, None, None, 0)
    bases, sizes, kinds = (_u64 * max(n, 1))(), (_u64 * max(n, 1))(), (_int * max(n, 1))()
    m = _library_ranges(bases, sizes, kinds, n)
    return [(bases[i], sizes[i], kinds[i]) for i in range(min(m, n))]


# ---------------------------------------------------------------- the audit (CGREUSE_AUDIT=1)
def audit_start(ranges):
    """Start auditing `ranges` ([(start, end)], sorted and disjoint): False when the process did
    not start with CGREUSE_AUDIT=1."""
    flat = (_u64 * (2 * len(ranges)))(*[x for r in ranges for x in r])
    return _audit_start(flat, len(ranges)) == 0


def audit_hits():
    """Stop the audit; its hits, one per (range, operation, argument, offset): {range: the range's
    index, operation, count, first: the first address, argument and offset: where the word is in
    the kernel's arguments (-1 and 0 for copies, memsets and NCCL), grid: that launch's gridDim.x,
    raw: the argument's first 4 KiB at the first hit}."""
    out = []
    rng, arg, off, raw_n = _int(), _int(), _int(), _int()
    count, first, grid = _u64(), _u64(), ctypes.c_uint()
    op, raw = ctypes.create_string_buffer(512), ctypes.create_string_buffer(4096)
    for i in range(_audit_stop()):
        if _audit_hit(i, rng, count, first, op, 512, arg, off, grid, raw, 4096, raw_n) == 0:
            out.append(
                {
                    "range": rng.value,
                    "operation": op.value.decode(errors="replace"),
                    "count": count.value,
                    "first": first.value,
                    "argument": arg.value,
                    "offset": off.value,
                    "grid": grid.value,
                    "raw": raw.raw[: raw_n.value],
                }
            )
    return out


def audit_counts():
    """What the running (or last) audit saw: eager kernel launches, copies and memsets, and the
    words in audited memory it left out as stale (unused slots of argument structs)."""
    names = ("launches", "copies", "memsets", "stale_words")
    out = (_u64 * len(names))()
    _audit_counts(out)
    return dict(zip(names, out))


def stale_ranges(name, arg, raw, grid, lo, hi):
    """The hook's stale rules (tests): [(start, end)] of argument `arg` (bytes `raw`) of kernel
    `name`, launched with `grid` blocks in x, that hold no address the kernel reads."""
    out = (_u64 * 64)()
    n = _stale_ranges(name.encode(), arg, raw, len(raw), grid, lo, hi, out, 32)
    return [(out[2 * i], out[2 * i + 1]) for i in range(min(n, 32))]
