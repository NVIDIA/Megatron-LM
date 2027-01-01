# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The window's freed addresses are used again: a process that allocates and frees, over time,
more memory than the window holds (here 1 GiB at a time, the allocator's cache emptied after each,
as an allocator that empties its cache at every step does) keeps allocating, at the same address.
One GPU, with libcgreuse_hook.so preloaded:

  CGREUSE_WINDOW=0 python window_test.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from cgreuse import hook  # noqa: E402


def main():
    keep = torch.ones(1, device="cuda")  # a context, the hook's windows, a block that stays
    hook.require()
    lo, hi = hook.window_range(hook.window())
    gib = 1 << 30
    n = (hi - lo) // gib + 16
    first = None
    for i in range(n):
        x = torch.empty(gib, dtype=torch.uint8, device="cuda")
        first = first or x.data_ptr()
        assert lo <= x.data_ptr() < hi and x.data_ptr() == first, (i, hex(x.data_ptr()))
        del x
        torch.cuda.empty_cache()
    assert keep.item() == 1
    print(
        f"window: {n} allocations of 1 GiB in a window of {(hi - lo) // gib} GiB, all at 0x{first:x}"
    )
    print("window: all checks passed")


if __name__ == "__main__":
    main()
