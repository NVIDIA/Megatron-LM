# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Which eager operations the audit sees. Run on one GPU with the hook preloaded:

    CGREUSE_WINDOW=0 CGREUSE_AUDIT=1 LD_PRELOAD=libcgreuse_hook.so PYTHONPATH=python \\
        python tests/audit_probe.py

For each operation on watched memory it prints the audit's hits and what it counted. An operation
without a hit is one the audit cannot see. It must see them all, and the probe fails otherwise:
PyTorch's own kernels and copies, which reach the driver through the CUDA runtime, cuBLAS's GEMMs,
which ask for the driver's entry points at their own version (the hook matches those by name), and
NCCL calls (on one rank), by every byte their buffers span: also a buffer that starts outside the
watched memory and reaches into it.
"""

import contextlib
import os
import tempfile

import torch
import torch.distributed as dist

from cgreuse import hook


def span(t):
    """The watched range of tensor `t`'s bytes."""
    return [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())]


def main():
    n = 1 << 20
    x = torch.zeros(n, device="cuda")  # the hook reserves its windows with the first context
    hook.require()
    y = torch.empty_like(x)
    a = torch.randn(1024, 1024, device="cuda")
    host = torch.ones(n)
    pinned = torch.ones(n).pin_memory()
    z = torch.zeros(2 * n, device="cuda")
    fd, store = tempfile.mkstemp()
    os.close(fd)
    dist.init_process_group("nccl", init_method=f"file://{store}", rank=0, world_size=1)
    dist.all_reduce(torch.zeros(1, device="cuda"))  # the communicator, before any audit
    ops = {
        "x.add_(1)": (x, lambda: x.add_(1)),
        "y.copy_(x)": (x, lambda: y.copy_(x)),
        "x.zero_()": (x, lambda: x.zero_()),
        "x.fill_(3)": (x, lambda: x.fill_(3)),
        "x.sum()": (x, lambda: x.sum()),
        "x[0].item()": (x, lambda: x[0].item()),
        "torch._foreach_add_([x], 1)": (x, lambda: torch._foreach_add_([x], 1.0)),
        "x.copy_(host) (pageable)": (x, lambda: x.copy_(host)),
        "x.copy_(pinned, non_blocking)": (x, lambda: x.copy_(pinned, non_blocking=True)),
        "x.cpu()": (x, lambda: x.cpu()),
        "x.view(1024, 1024) @ a (cuBLAS)": (x, lambda: x.view(1024, 1024) @ a),
        "all_reduce(x) (NCCL)": (x, lambda: dist.all_reduce(x)),
        "all_reduce(z), z[n:] watched (NCCL)": (z[n:], lambda: dist.all_reduce(z)),
    }
    unseen = []
    for name, (watched, op) in ops.items():
        torch.cuda.synchronize()
        if not hook.audit_start(span(watched)):
            raise SystemExit("the hook's audit is off: set CGREUSE_AUDIT=1")
        op()
        torch.cuda.synchronize()
        seen = {k: v for k, v in hook.audit_counts().items() if v}
        hits = sorted({h["operation"][:48] for h in hook.audit_hits()})
        if not hits:
            unseen.append(name)
        print(f"{name:38s} hits {hits or 'NONE'}; seen {seen}", flush=True)
    dist.destroy_process_group()
    with contextlib.suppress(FileNotFoundError):  # the store removes it when its last user leaves
        os.unlink(store)
    print("operations the audit did not see:", unseen or "none")
    if unseen:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
