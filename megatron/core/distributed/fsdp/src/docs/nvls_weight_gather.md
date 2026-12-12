# Experimental NVLS byte weight gathers

The experimental MFSDP runtime can stage MXFP8 data and scale-plane gathers
through a bounded CUDA symmetric-memory allocation. Each rank multicasts its
packed bytes into its assigned output range using the existing
`multimem_all_gather_v` kernel. MFSDP then copies the assembled bytes into its
ordinary unsharded weight storage. Quantization, reductions, gradients, optimizer
state, and the lifetime of unsharded Parameters are unchanged.

Enable it explicitly when constructing the context, before another symmetric
memory backend allocates storage:

```python
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    RuntimePolicy,
)

context = FsdpContext(
    runtime_policy=RuntimePolicy(nvls_all_gather_scratch_mb=512),
)
```

The default is zero, which leaves the existing transport unchanged. Each process
group that actually uses the transport retains at most the configured scratch
capacity per GPU, shared across that context's weights. The single scratch slot
has a reuse barrier after every output copy, including across CUDA streams.
Only compact plan metadata is cached; no data pointers into resizable MFSDP
storage are cached. Independent contexts own independent scratch allocations.

All ranks must use the same capacity and collective order. NVLink multicast,
Triton, and a PyTorch symmetric-memory allocator exposing multicast are required. An explicitly
enabled transport fails if multicast is unavailable on a group member. It cannot
be combined with `use_symmetric_memory=True`, which selects PyTorch's NCCL
symmetric-memory allocator, or with another active symmetric-memory backend that does not expose multicast.
The transport uses the existing `SymmetricMemoryBuffer` initialization and does
not change the process-global allocator backend.

The fast path covers one-dimensional, power-of-two process groups with at least
two ranks, uint8 planes, and complete eight-byte-aligned shard partitions that
fit the scratch allocation. Uneven and empty shards are supported, including
non-global process groups. Floating-point buffers, multi-axis layouts,
oversized/unaligned planes, and CUDA graph capture retain the existing NCCL path.

## Prototype measurement

A prior 72-GB300 training prototype compared cached NCCL with this single-slot
NVLS transport in 15 shuffled ABBA/BAAB blocks. Both settings processed identical
prepared CPU inputs within each block. There were 30 measured updates per setting,
after excluding eight warmup/profiled updates:

| Complete update | Cached NCCL | NVLS |
|---|---:|---:|
| Median | 11.193180 s | 10.665617 s |
| Mean | 11.225821 s | 10.744454 s |
| p95 | 11.640097 s | 11.131940 s |

The mean paired block difference was -0.481368 s, with a descriptive block-bootstrap
95% interval of [-0.576702, -0.361118] s. The median was 4.713% lower. These timings
included scratch reuse synchronization and the output copy; the same 512 MiB
scratch allocation remained resident in both settings after warmup.

This is historical prototype evidence, not a benchmark of the current-main port.
Model, optimizer and RNG state advanced across blocks, and the result does not
establish training-quality equivalence, gains on other machines, a GTP speedup,
or a memory reduction. GDP/CP summary gathers and the later two-slot transport
experiment are separate changes.

## Correctness replay

On Blackwell NVLink GPUs, run the registered determinism test through the normal
distributed unit-test runner. Its fresh worker processes isolate the CUDA
symmetric-memory backend from the suite's NCCL symmetric-memory tests:

```bash
uv run python -m torch.distributed.run --standalone --nproc-per-node=4 -m pytest -q \
  tests/unit_tests/determinism/kernels/test_nvls_byte_all_gather.py
```

The replay checks changing byte payloads with alternating streams, scratch reuse,
uneven/empty/permuted ranges, nonzero-global-rank subgroups, padded and unpadded
MXFP8 data/scale planes, and losses, FP32 gradients and Adam weights against NCCL.
