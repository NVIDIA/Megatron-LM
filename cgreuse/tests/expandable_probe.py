# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""What PyTorch's expandable segments do on this stack: the address-space reservations and page
mappings of the caching allocator (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True), whether a
CUDA graph's private pool uses them, and how the snapshot reports them. Prints one line per
snapshot segment and the driver calls the hook saw (CGREUSE_DEBUG=1 in the job)."""

import os

import torch

torch.cuda.set_device(0)
print("alloc conf:", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "torch", torch.__version__)
small = [torch.randn(1000, device="cuda") for _ in range(4)]  # small pool
big = torch.empty(300 << 20, dtype=torch.uint8, device="cuda")  # large pool, 300 MiB
mid = torch.empty(30 << 20, dtype=torch.uint8, device="cuda")
side = torch.cuda.Stream()
with torch.cuda.stream(side):
    on_side = torch.empty(50 << 20, dtype=torch.uint8, device="cuda")  # another stream
x = torch.randn(1024, 1024, device="cuda")
y = x @ x  # cuBLAS's handle and workspace, before the capture
g = torch.cuda.CUDAGraph(keep_graph=True)
torch.cuda.synchronize()
with torch.cuda.graph(g):
    y = x @ x
    z = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")
    z.fill_(1)
    w = torch.empty(4000, device="cuda").fill_(2)
torch.cuda.synchronize()
for seg in torch.cuda.memory_snapshot():
    keys = ("address", "total_size", "segment_type", "segment_pool_id", "is_expandable", "stream")
    head = {k: (hex(seg[k]) if k == "address" else seg[k]) for k in keys if k in seg}
    blocks = [(hex(b.get("address", 0)), b["size"], b["state"]) for b in seg["blocks"][:3]]
    print("segment", head, len(seg["blocks"]), "blocks, first", blocks)
for name, t in (
    ("big", big),
    ("mid", mid),
    ("on_side", on_side),
    ("z (graph pool)", z),
    ("w (graph pool)", w),
    ("small[0]", small[0]),
):
    print(f"{name}: 0x{t.data_ptr():x}")
print("reserved", torch.cuda.memory_reserved() >> 20, "MiB")
