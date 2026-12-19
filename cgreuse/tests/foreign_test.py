# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Device memory outside the window that a captured kernel names: a global of a loaded module, as
Transformer Engine keeps cuBLAS's scalars 1 and 0 (the beta of its NVFP4 GEMMs) in its library's
constant memory and sets them on first use. SAVE copies such memory into the archive and points the
kernel at the copy, so that the graph LOADs without that module's state in the LOAD process, which
has loaded the module (perhaps at another address) but not set the global. A graph that copies
from the global (a copy node, whose address LOAD cannot point elsewhere) is refused. One GPU:

  python foreign_test.py build                              (the test's extension, no hook)
  CGREUSE_WINDOW=0 python foreign_test.py save <dir>        (libcgreuse_hook.so preloaded)
  CGREUSE_WINDOW=1 python foreign_test.py load <dir>
"""

import json
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cgreuse  # noqa: E402
from cgreuse import hook  # noqa: E402

CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__device__ float g_scale;  // a global of this module, outside cgreuse's window

__global__ void scale_kernel(float* out, const float* inp, const float* s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = inp[i] * *s;
}

int64_t scale_address() {
  void* p = nullptr;
  C10_CUDA_CHECK(cudaGetSymbolAddress(&p, g_scale));
  return reinterpret_cast<int64_t>(p);
}

void set_scale(double v) {
  float f = static_cast<float>(v);
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_scale, &f, sizeof f));
}

// The scale through a pointer argument, as cuBLAS reads alpha and beta in device pointer mode.
void scale(torch::Tensor out, torch::Tensor inp) {
  const int n = static_cast<int>(inp.numel());
  scale_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      out.data_ptr<float>(), inp.data_ptr<float>(),
      reinterpret_cast<const float*>(scale_address()), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
CPP = "int64_t scale_address(); void set_scale(double v); void scale(torch::Tensor, torch::Tensor);"
N, SCALE = 1 << 20, 3.0


def extension():
    return load_inline(
        "cgreuse_foreign_test",
        cpp_sources=CPP,
        cuda_sources=CUDA,
        functions=["scale_address", "set_scale", "scale"],
        verbose=False,
    )


def run_save(d):
    m = extension()
    m.set_scale(SCALE)  # as Transformer Engine sets its scalars on first use
    inp = torch.arange(N, dtype=torch.float32, device="cuda")
    out = torch.zeros_like(inp)
    hook.require()  # (the hook reserves its windows once a context is current)
    s = torch.cuda.Stream()
    torch.cuda.synchronize()
    before = {b for b, _ in hook.allocations()}
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=s):
        m.scale(out, inp)
    pool = [b for b, _ in hook.allocations() if b not in before]
    graph.instantiate()
    summary = cgreuse.save(
        os.path.join(d, "archive"), graph, state={"inp": inp}, io={"out": out}, pool=pool
    )
    graph.replay()
    torch.cuda.synchronize()
    outside = summary["addresses_outside_window"]
    res = {
        "role": "save",
        "global": hex(m.scale_address()),
        "replay_correct": torch.equal(out, inp * SCALE),
        "outside_window": outside,
    }
    # A copy from that global (a copy node, not a kernel argument): LOAD would issue it on the same
    # address, which is not that global in the LOAD process. SAVE refuses it, writing nothing.
    src = cgreuse.ext().tensor_at(m.scale_address(), [1], [1], torch.float32)
    dst = torch.zeros(1, device="cuda")
    copy = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(copy, stream=s):
        dst.copy_(src)
    copy.instantiate()
    try:
        cgreuse.save(os.path.join(d, "copy"), copy, state={}, io={"dst": dst}, pool=[])
    except RuntimeError as e:
        res["copy_refused"] = str(e)
    print("FOREIGN " + json.dumps(res), flush=True)
    assert res["replay_correct"] and len(outside) == 1 and "copy" in next(iter(outside.values()))
    assert res.get("copy_refused") and not os.path.exists(os.path.join(d, "copy"))


def run_load(d):
    m = extension()
    here = m.scale_address()  # this process has the module, its global not set
    inp = torch.arange(N, dtype=torch.float32, device="cuda")
    hook.require()
    g = cgreuse.load(os.path.join(d, "archive"), state={"inp": inp}, verify=True)
    g.replay()
    torch.cuda.synchronize()
    res = {
        "role": "load",
        "global": hex(here),
        "correct": torch.equal(g.tensor("out"), inp * SCALE),
        "rebuilt_graph_differs": g.mismatches[:4],
    }
    print("FOREIGN " + json.dumps(res), flush=True)
    assert res["correct"]


if __name__ == "__main__":
    role = sys.argv[1]
    if role == "build":
        extension()
    else:
        os.makedirs(sys.argv[2], exist_ok=True)
        (run_save if role == "save" else run_load)(sys.argv[2])
