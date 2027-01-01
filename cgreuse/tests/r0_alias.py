# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Can one physical allocation be used through two virtual address ranges at the same time?
The memory mapping that LOAD relies on.

Each rank (one GPU) creates one allocation with CUDA's virtual memory API, maps it at two ranges A
and B, and checks, bit for bit:
  1. data written through A reads back through B (PyTorch elementwise kernels, a copy);
  2. cuBLAS: a GEMM reading its input through B equals the GEMM on a plain copy; a GEMM writing its
     output through A reads back through B;
  3. a CUDA graph whose kernels write through A and read through B, replayed several times;
  4. one kernel reading through A and B at once, and one reading A and writing B;
  5. NCCL all-reduce on A (and on B), read back through the other range;
and measures what a mapping costs (map + set access, unmap, per 2 MiB) and whether a large GEMM runs
slower through an alias.

usage: torchrun --nproc_per_node=<n> r0_alias.py   (prints one JSON line per rank)
"""

import ctypes
import json
import os
import time

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load_inline

# ------------------------------------------------------------------ driver API through ctypes
cu = ctypes.CDLL("libcuda.so.1")
CUdeviceptr = ctypes.c_uint64
Handle = ctypes.c_uint64


class MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class AllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class AllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", MemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", AllocFlags),
    ]


class AccessDesc(ctypes.Structure):
    _fields_ = [("location", MemLocation), ("flags", ctypes.c_int)]


ALLOCATION_TYPE_PINNED, LOCATION_TYPE_DEVICE, PROT_READWRITE = 1, 1, 3


def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUresult {rc}")


def prop_for(dev):
    p = AllocationProp()
    p.type = ALLOCATION_TYPE_PINNED
    p.location = MemLocation(LOCATION_TYPE_DEVICE, dev)
    return p


def granularity(dev):
    g = ctypes.c_size_t()
    check(
        cu.cuMemGetAllocationGranularity(ctypes.byref(g), ctypes.byref(prop_for(dev)), 0),
        "cuMemGetAllocationGranularity",
    )
    return g.value


def reserve(size, align):
    p = CUdeviceptr()
    check(
        cu.cuMemAddressReserve(
            ctypes.byref(p),
            ctypes.c_size_t(size),
            ctypes.c_size_t(align),
            CUdeviceptr(0),
            ctypes.c_ulonglong(0),
        ),
        "cuMemAddressReserve",
    )
    return p.value


def create(size, dev):
    h = Handle()
    check(
        cu.cuMemCreate(
            ctypes.byref(h),
            ctypes.c_size_t(size),
            ctypes.byref(prop_for(dev)),
            ctypes.c_ulonglong(0),
        ),
        "cuMemCreate",
    )
    return h.value


def map_rw(va, size, offset, handle, dev):
    check(
        cu.cuMemMap(
            CUdeviceptr(va),
            ctypes.c_size_t(size),
            ctypes.c_size_t(offset),
            Handle(handle),
            ctypes.c_ulonglong(0),
        ),
        "cuMemMap",
    )
    desc = AccessDesc(MemLocation(LOCATION_TYPE_DEVICE, dev), PROT_READWRITE)
    check(
        cu.cuMemSetAccess(
            CUdeviceptr(va), ctypes.c_size_t(size), ctypes.byref(desc), ctypes.c_size_t(1)
        ),
        "cuMemSetAccess",
    )


def unmap(va, size):
    check(cu.cuMemUnmap(CUdeviceptr(va), ctypes.c_size_t(size)), "cuMemUnmap")


# ------------------------------------------------------------------ tensors over raw memory
ext = load_inline(
    name="r0_from_blob",
    cpp_sources="""
#include <torch/extension.h>
torch::Tensor from_blob(int64_t ptr, std::vector<int64_t> sizes, at::ScalarType dtype,
                        int64_t device) {
  auto opts = torch::TensorOptions().dtype(dtype).device(torch::kCUDA, device);
  return torch::from_blob(reinterpret_cast<void*>(ptr), sizes, [](void*) {}, opts);
}
""",
    functions=["from_blob"],
    verbose=False,
)


def view(va, shape, dtype, dev):
    return ext.from_blob(int(va), list(shape), dtype, dev)


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(dev)
    torch.zeros(1, device="cuda")  # the runtime's primary context is now current on this thread
    g = granularity(dev)
    size = 256 << 20
    out = {"rank": rank, "granularity": g, "checks": {}, "errors": []}

    def ok(name, cond):
        out["checks"][name] = bool(cond)

    a, b = reserve(size, g), reserve(size, g)
    h = create(size, dev)
    map_rw(a, size, 0, h, dev)
    try:
        map_rw(b, size, 0, h, dev)  # the question: a second mapping of the same allocation
        out["second_mapping"] = "ok"
    except RuntimeError as e:
        out["second_mapping"] = str(e)
        print(json.dumps(out), flush=True)
        raise
    n = size // 4
    ta, tb = view(a, [n], torch.float32, dev), view(b, [n], torch.float32, dev)

    # 1. write through A, read through B
    src = torch.randn(n, device="cuda")
    ta.copy_(src)
    torch.cuda.synchronize()
    ok("copy A -> read B", torch.equal(tb, src))
    tb.mul_(3.0)
    torch.cuda.synchronize()
    ok("write B -> read A", torch.equal(ta, src * 3.0))

    # 2. cuBLAS through aliases
    m = 4096
    xa = view(a, [m, m], torch.bfloat16, dev)
    xb = view(b, [m, m], torch.bfloat16, dev)
    x_plain = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    xa.copy_(x_plain)
    y_plain = x_plain @ w
    y_alias = xb @ w
    ok("GEMM input through B == plain", torch.equal(y_plain, y_alias))
    ya = view(a + (64 << 20), [m, m], torch.bfloat16, dev)
    yb = view(b + (64 << 20), [m, m], torch.bfloat16, dev)
    torch.matmul(x_plain, w, out=ya)
    torch.cuda.synchronize()
    ok("GEMM output through A -> read B", torch.equal(yb, y_plain))

    # 3. a CUDA graph: write through A, read through B, several replays
    ga = view(a + (128 << 20), [1 << 20], torch.float32, dev)
    gb = view(b + (128 << 20), [1 << 20], torch.float32, dev)
    ga.fill_(1.0)
    res = torch.empty(1 << 20, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        ga.mul_(2.0)  # kernel 1 writes through A
        torch.add(gb, 1.0, out=res)  # kernel 2 reads through B
    torch.cuda.current_stream().wait_stream(s)
    ga.fill_(1.0)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    ok("graph: write A, read B, 3 replays", torch.equal(res, torch.full_like(res, 9.0)))

    # 4. one kernel with both addresses
    ta.copy_(src)
    both = ta + tb
    ok("one kernel reads A and B", torch.equal(both, src * 2))
    torch.add(ta, 1.0, out=tb)  # reads A[i], writes B[i]: the same element
    torch.cuda.synchronize()
    ok("one kernel reads A, writes B", torch.equal(ta, src + 1.0))

    # 5. NCCL through aliases
    ta.fill_(float(rank + 1))
    dist.all_reduce(ta)
    torch.cuda.synchronize()
    expect = float(sum(range(1, world + 1)))
    ok("all-reduce on A -> read B", bool((tb == expect).all()))
    tb.fill_(float(rank + 1))
    dist.all_reduce(tb)
    torch.cuda.synchronize()
    ok("all-reduce on B -> read A", bool((ta == expect).all()))

    # 6. what a mapping costs. A slice of an allocation (offset != 0) cannot be mapped (CUDA
    # reports NOT_SUPPORTED): only whole allocations can be aliased. So: 512 allocations of 2 MiB,
    # each mapped a second time, then unmapped; and one whole 1 GiB allocation mapped a second time.
    big = 1 << 30
    hb = create(big, dev)
    base = reserve(big, g)
    try:
        map_rw(base + g, g, g, hb, dev)
        out["slice_mapping"] = "ok"
        unmap(base + g, g)
    except RuntimeError as e:
        out["slice_mapping"] = str(e)
    k = 512
    hs = [create(g, dev) for _ in range(k)]
    firsts = reserve(k * g, g)
    for i in range(k):
        map_rw(firsts + i * g, g, 0, hs[i], dev)
    t0 = time.perf_counter()
    for i in range(k):
        map_rw(base + i * g, g, 0, hs[i], dev)
    t1 = time.perf_counter()
    for i in range(k):
        unmap(base + i * g, g)
    t2 = time.perf_counter()
    map_rw(base, big, 0, hb, dev)
    whole1 = time.perf_counter()
    out["alias_us_per_2MiB_allocation"] = round((t1 - t0) / k * 1e6, 2)
    out["unmap_us_per_2MiB"] = round((t2 - t1) / k * 1e6, 2)
    out["alias_1GiB_allocation_us"] = round((whole1 - t2) * 1e6, 1)

    # 7. a large GEMM through an alias vs plain memory
    alias2 = reserve(big, g)
    map_rw(alias2, big, 0, hb, dev)
    m2 = 8192
    x_alias = view(alias2, [m2, m2], torch.bfloat16, dev)
    x_alias.copy_(torch.randn(m2, m2, device="cuda", dtype=torch.bfloat16))
    x_plain2 = x_alias.clone()
    w2 = torch.randn(m2, m2, device="cuda", dtype=torch.bfloat16)

    def bench(x):
        for _ in range(5):
            x @ w2
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            x @ w2
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / 50 * 1e3

    ok("large GEMM through alias == plain", torch.equal(x_alias @ w2, x_plain2 @ w2))
    # The same data in PyTorch's memory, at the allocation's first mapping (base), and at a second
    # mapping (alias2): five interleaved rounds of 200 GEMMs each, medians.
    x_first = view(base, [m2, m2], torch.bfloat16, dev)
    times = {"torch memory": [], "first VMM mapping": [], "second VMM mapping (alias)": []}

    def bench_n(x, n=200):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            x @ w2
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1e3

    for x in (x_plain2, x_first, x_alias):
        bench_n(x, 20)
    for _ in range(5):
        for name, x in (
            ("torch memory", x_plain2),
            ("first VMM mapping", x_first),
            ("second VMM mapping (alias)", x_alias),
        ):
            times[name].append(bench_n(x))
    out["gemm_ms_median"] = {k: round(sorted(v)[2], 4) for k, v in times.items()}
    out["gemm_ms_rounds"] = {k: [round(t, 4) for t in v] for k, v in times.items()}
    out["all_ok"] = all(out["checks"].values())
    print("R0 " + json.dumps(out), flush=True)
    # Every rank exits with the same status: one rank's failed check fails them all.
    t = torch.tensor([int(out["all_ok"])], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    ok = bool(t.item())
    dist.barrier()
    dist.destroy_process_group()
    if not ok:
        raise SystemExit("R0: a check failed on some rank")


if __name__ == "__main__":
    main()
