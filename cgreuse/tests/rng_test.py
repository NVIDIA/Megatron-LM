# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The generators a captured graph draws from: LOAD advances only those capture_rng() recorded, so
SAVE refuses a graph that draws from a generator without a record of its increment
(cgreuse.generator_increments), before it needs the hook or writes anything: one besides those it
is given, or one it is given without its record. PyTorch registers the default generator at the
capture's start and those the caller registers; from 2.14 on, every generator the captured kernels
draw from, as they draw. One GPU, the runtime extension only:

  CGREUSE_EXT_DIR=<dir> python rng_test.py
"""

import os
import sys
import tempfile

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


def refused(graph, **kwargs):
    """Why SAVE refused `graph` (save()'s arguments `kwargs`), having written nothing; None if it
    did not."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "archive")
        try:
            cgreuse.save(path, graph, state={}, io={}, pool=[], **kwargs)
        except RuntimeError as e:
            assert not os.path.exists(path)
            return str(e)
    return None


def main():
    torch.cuda.init()  # (the default generators exist once CUDA is initialized)
    graph, records, default = capture()
    drawn, others = cgreuse.generator_increments(graph, {"default": default})
    print(f"default generator only: increments {drawn}, {others} others, records {records}")
    assert others == 0 and [r["name"] for r in records] == ["default"]
    assert drawn["default"] == records[0]["increment"] > 0
    # Its dropout without the default generator's record: refused (its numbers would repeat).
    why = refused(graph, rng=(), generators={"default": default})
    print(f"no record of the default generator: SAVE refused: {why}")
    assert why

    extra = torch.Generator(device="cuda")
    extra.manual_seed(7)
    graph, records, default = capture(extra)
    drawn, others = cgreuse.generator_increments(graph, {"default": default})
    print(f"a second generator: {others} others")
    assert others == 1
    drawn, others = cgreuse.generator_increments(graph, {"default": default, "extra": extra})
    print(f"... once it is named too: increments {drawn}, {others} others")
    assert others == 0 and drawn["extra"] > 0
    # SAVE with the default generator's records only: refused when the extra generator is not
    # given, and when it is given without its record.
    for generators in ({"default": default}, {"default": default, "extra": extra}):
        why = refused(graph, rng=records, generators=generators)
        print(f"generators {sorted(generators)}, records of the default one: SAVE refused: {why}")
        assert why
    print("rng: all checks passed")


if __name__ == "__main__":
    main()
