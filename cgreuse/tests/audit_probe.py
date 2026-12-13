# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Which eager operations the audit sees. Run on one GPU with the hook preloaded:

    CGREUSE_WINDOW=0 CGREUSE_AUDIT=1 LD_PRELOAD=libcgreuse_hook.so PYTHONPATH=python \\
        python tests/audit_probe.py

For each operation on a watched tensor it prints the audit's hits and what it counted. An operation
without a hit is one the audit cannot see. It must see them all: PyTorch's own kernels and copies,
which reach the driver through the CUDA runtime, and cuBLAS's GEMMs, which ask for the driver's
entry points at their own version (the hook matches those by name).
"""

import torch

from cgreuse import hook


def main():
    n = 1 << 20
    x = torch.zeros(n, device="cuda")  # the hook reserves its windows with the first context
    hook.require()
    y = torch.empty_like(x)
    a = torch.randn(1024, 1024, device="cuda")
    host = torch.ones(n)
    pinned = torch.ones(n).pin_memory()
    ops = {
        "x.add_(1)": lambda: x.add_(1),
        "y.copy_(x)": lambda: y.copy_(x),
        "x.zero_()": lambda: x.zero_(),
        "x.fill_(3)": lambda: x.fill_(3),
        "x.sum()": lambda: x.sum(),
        "x[0].item()": lambda: x[0].item(),
        "torch._foreach_add_([x], 1)": lambda: torch._foreach_add_([x], 1.0),
        "x.copy_(host) (pageable)": lambda: x.copy_(host),
        "x.copy_(pinned, non_blocking)": lambda: x.copy_(pinned, non_blocking=True),
        "x.cpu()": lambda: x.cpu(),
        "x.view(1024, 1024) @ a (cuBLAS)": lambda: x.view(1024, 1024) @ a,
    }
    ranges = [(x.data_ptr(), x.data_ptr() + x.numel() * x.element_size())]
    unseen = []
    for name, op in ops.items():
        torch.cuda.synchronize()
        if not hook.audit_start(ranges):
            raise SystemExit("the hook's audit is off: set CGREUSE_AUDIT=1")
        op()
        torch.cuda.synchronize()
        seen = {k: v for k, v in hook.audit_counts().items() if v}
        hits = sorted({h["operation"][:48] for h in hook.audit_hits()})
        if not hits:
            unseen.append(name)
        print(f"{name:34s} hits {hits or 'NONE'}; seen {seen}", flush=True)
    print("operations the audit did not see:", unseen or "none")


if __name__ == "__main__":
    main()
