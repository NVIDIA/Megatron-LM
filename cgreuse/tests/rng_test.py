# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The generators a captured graph draws from: LOAD advances only those capture_rng() recorded, so
SAVE must refuse a graph that registered another one (cgreuse.other_generators). PyTorch registers
the default generator at the capture's start and those the caller registers; from 2.14 on, every
generator the captured kernels draw from, as they draw. One GPU, the runtime extension only:

  CGREUSE_EXT_DIR=<dir> python rng_test.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cgreuse  # noqa: E402


def capture(extra=None):
    """A graph of a dropout (the default generator) and, with `extra`, a draw from that generator
    too; its capture_rng() records of the default generator."""
    default = torch.cuda.default_generators[torch.cuda.current_device()]
    x = torch.ones(1 << 16, device="cuda")

    def step():
        y = torch.nn.functional.dropout(x, 0.5)
        if extra is not None:
            y = y + torch.rand(x.shape, device="cuda", generator=extra)
        return y

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()  # eager first: lazy initialization
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    if extra is not None:
        graph.register_generator_state(extra)  # (a deprecated no-op from 2.14 on: it draws)
    with torch.cuda.graph(graph, stream=s):
        step()
        records = cgreuse.capture_rng({"default": default}, s)
    return graph, records, default


def main():
    torch.cuda.init()  # (the default generators exist once CUDA is initialized)
    graph, records, default = capture()
    other = cgreuse.other_generators(graph, {"default": default})
    print(f"default generator only: {other} other generators, records {records}")
    assert other == 0 and [r["name"] for r in records] == ["default"]
    assert records[0]["increment"] > 0

    extra = torch.Generator(device="cuda")
    extra.manual_seed(7)
    graph, records, default = capture(extra)
    other = cgreuse.other_generators(graph, {"default": default})
    named = cgreuse.other_generators(graph, {"default": default, "extra": extra})
    print(f"a second generator: {other} other generators, {named} once it is named too")
    assert other == 1 and named == 0
    print("rng: all checks passed")


if __name__ == "__main__":
    main()
