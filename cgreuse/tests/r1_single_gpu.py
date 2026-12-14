# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The runtime on one GPU: one training step of a small model captured in one process (SAVE),
LOADed in a new process through aliased memory, and compared bit for bit. No Megatron.

  save: steps 1-3 eager; step 4 captured, replayed and written to <dir>/archive; steps 5-6
        replayed and a checkpoint written; steps 7-12 replayed (the reference).
  load: the model state from the checkpoint, the graph from the archive (no warmup, no capture),
        steps 7-12; losses and final parameters compared with the reference.
        --shift allocates 100 MiB first, so every tensor of this process moves; --move moves
        the state to the graph's addresses instead of aliasing it.

The step: the input copied into a workspace (made at the first step, outside the capture's pool,
written whole before it is read: save(workspaces=...) leaves its bytes out and LOAD fills it with
0xff), linear, layer norm, GELU, dropout (the CUDA generator), a bf16 linear with a residual,
linear, cross entropy, backward into one flat gradient buffer, gradient-norm clipping, SGD with
momentum on the flat buffers, the loss copied to an output tensor.

usage (libcgreuse_hook.so preloaded):
  CGREUSE_WINDOW=0 python r1_single_gpu.py save <dir>
  CGREUSE_WINDOW=1 python r1_single_gpu.py load <dir> [--shift]
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cgreuse  # noqa: E402
from cgreuse import hook  # noqa: E402

D, H, C, B = 1024, 2048, 1024, 512
NPARAM = 16 << 20  # elements of each flat buffer: 64 MiB of float32, an allocation of its own
LR, MOMENTUM = 0.05, 0.9
P_DROP = float(os.environ.get("R1_DROPOUT", "0.1"))  # R1_DROPOUT=0: no dropout, no RNG
BF16 = os.environ.get("R1_BF16", "1") == "1"  # R1_BF16=0: the middle linear in float32
CAPTURE_STEP, CKPT_STEP, LAST_STEP = 4, 6, 12
LAYOUT = [
    ("w1", (H, D)),
    ("b1", (H,)),
    ("ln_w", (H,)),
    ("ln_b", (H,)),
    ("w2", (H, H)),
    ("b2", (H,)),
    ("w3", (C, H)),
]


def views(flat):
    out, at = {}, 0
    for name, shape in LAYOUT:
        n = math.prod(shape)
        out[name] = flat[at : at + n].view(shape)
        at += n
    return out


class Model:
    def __init__(self):
        # The state, allocated before anything else of the model.
        self.param = torch.zeros(NPARAM, device="cuda")
        self.grad = torch.zeros(NPARAM, device="cuda")
        self.mom = torch.zeros(NPARAM, device="cuda")
        p, g = views(self.param), views(self.grad)
        self.w = {}
        for name in p:
            leaf = p[name].detach().requires_grad_()  # shares the flat buffer's memory
            leaf.grad = g[name]  # backward accumulates into the flat gradient buffer
            self.w[name] = leaf
        self.work = None

    def init(self):
        gen = torch.Generator().manual_seed(0)
        cpu = torch.zeros(NPARAM)
        v = views(cpu)
        for name in ("w1", "w2", "w3"):
            v[name].normal_(0.0, 0.02, generator=gen)
        v["ln_w"].fill_(1.0)
        self.param.copy_(cpu)

    def state(self):
        return {"param": self.param, "grad": self.grad, "mom": self.mom}

    def step(self, x, y, loss_out):
        w = self.w
        self.grad.zero_()
        if self.work is None:
            self.work = torch.empty(B, D, device="cuda")
        self.work.copy_(x)
        h = F.linear(self.work, w["w1"], w["b1"])
        h = F.layer_norm(h, (H,), w["ln_w"], w["ln_b"])
        h = F.gelu(h)
        if P_DROP:
            h = F.dropout(h, P_DROP, training=True)
        if BF16:
            h = h + F.linear(h.bfloat16(), w["w2"].bfloat16(), w["b2"].bfloat16()).float()
        else:
            h = h + F.linear(h, w["w2"], w["b2"])
        loss = F.cross_entropy(F.linear(h, w["w3"]), y)
        loss.backward()
        scale = torch.clamp(1.0 / (self.grad.norm() + 1e-6), max=1.0)
        self.grad.mul_(scale)
        self.mom.mul_(MOMENTUM).add_(self.grad)
        self.param.add_(self.mom, alpha=-LR)
        loss_out.copy_(loss.detach())


def feed(step, x, y):
    g = torch.Generator().manual_seed(1000 + step)
    x.copy_(torch.randn(B, D, generator=g))
    y.copy_(torch.randint(0, C, (B,), generator=g))


def bits(loss):
    return loss.view(torch.int32).item()


def digest(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def run_save(d):
    torch.manual_seed(1234)
    model = Model()
    hook.require()
    model.init()
    x = torch.empty(B, D, device="cuda")
    y = torch.empty(B, dtype=torch.long, device="cuda")
    loss = torch.zeros((), device="cuda")
    gen = torch.cuda.default_generators[torch.cuda.current_device()]
    losses = {}

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for step in range(1, CAPTURE_STEP):
            off = gen.get_offset()
            feed(step, x, y)
            model.step(x, y, loss)
            losses[step] = bits(loss)
        eager_increment = gen.get_offset() - off
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    before = {b for b, _ in hook.allocations()}
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=s):
        model.step(x, y, loss)
        records = cgreuse.capture_rng({"default": gen}, s)  # (none without dropout)
    pool = [b for b, _ in hook.allocations() if b not in before]
    graph.instantiate()

    # Step 4, the first replay, shows how far a replay moves the generator's offset: as far as
    # capture_rng() recorded.
    feed(CAPTURE_STEP, x, y)
    off0 = gen.get_offset()
    graph.replay()
    torch.cuda.synchronize()
    increment = gen.get_offset() - off0
    losses[CAPTURE_STEP] = bits(loss)

    summary = cgreuse.save(
        os.path.join(d, "archive"),
        graph,
        state=model.state(),
        io={"x": x, "y": y, "loss": loss},
        pool=pool,
        rng=records,
        workspaces={"work": model.work},
    )
    # PyTorch's replay prologue wrote (seed, offset before the replay) where the kernels read them;
    # LOAD's replay() does the same.
    rng, prologue_ok = (summary["rng"] or [None])[0], None
    if rng:
        at = cgreuse.ext().tensor_at
        seed_dev = at(rng["seed"], [1], [1], torch.int64).item() % (1 << 64)
        offset_dev = at(rng["offset"], [1], [1], torch.int64).item()
        prologue_ok = seed_dev == gen.initial_seed() and offset_dev == off0

    for step in range(CAPTURE_STEP + 1, LAST_STEP + 1):
        feed(step, x, y)
        graph.replay()
        losses[step] = bits(loss)
        if step == CKPT_STEP:
            torch.save(
                {
                    "param": model.param.cpu(),
                    "mom": model.mom.cpu(),
                    "rng": torch.cuda.get_rng_state(),
                },
                os.path.join(d, "ckpt.pt"),
            )
    ref = {
        "losses": {str(k): v for k, v in losses.items()},
        "param_sha256": digest(model.param),
        "rng_increment": increment,
        "eager_increment": eager_increment,
        "prologue_matches_pytorch": prologue_ok,
        "pool_allocations": len(pool),
        "window_allocations": len(hook.allocations()),
        "summary": summary,
    }
    with open(os.path.join(d, "reference.json"), "w") as f:
        json.dump(ref, f, indent=1)
    print(
        "R1 "
        + json.dumps(
            {
                "role": "save",
                "summary": summary,
                "rng_increment": increment,
                "rng_recorded_as_replayed": [r["increment"] for r in records]
                == ([increment] if increment else []),
                "eager_increment": eager_increment,
                "prologue_ok": prologue_ok,
                "workspace_left_out": summary["workspaces_MiB"] == B * D * 4 / 2**20,
                "loss_steps_1_12": [struct_float(v) for v in losses.values()],
            }
        ),
        flush=True,
    )


def struct_float(b):
    return torch.tensor([b], dtype=torch.int32).view(torch.float32).item()


def run_load(d, shift, move=False):
    with open(os.path.join(d, "reference.json")) as f:
        ref = json.load(f)
    junk = torch.empty(100 << 20, dtype=torch.uint8, device="cuda") if shift else None
    model = Model()
    hook.require()
    ckpt = torch.load(os.path.join(d, "ckpt.pt"))
    model.param.copy_(ckpt["param"])
    model.mom.copy_(ckpt["mom"])
    torch.cuda.set_rng_state(ckpt["rng"])
    t0 = time.perf_counter()
    g = cgreuse.load(os.path.join(d, "archive"), state=model.state(), verify=True, force_move=move)
    load_seconds = time.perf_counter() - t0
    x, y, loss = g.tensor("x"), g.tensor("y"), g.tensor("loss")
    got = {}
    for step in range(CKPT_STEP + 1, LAST_STEP + 1):
        feed(step, x, y)
        g.replay()
        got[step] = bits(loss)
    equal = sum(got[s] == ref["losses"][str(s)] for s in got)
    param_equal = digest(model.param) == ref["param_sha256"]
    out = {
        "role": "load",
        "shift": shift,
        "move": move,
        "state_placed": g.placed,
        "losses_bitwise_equal": f"{equal}/{len(got)}",
        "final_param_equal": param_equal,
        "load_seconds": round(load_seconds, 3),
        "load_breakdown": g.seconds,
        "graph_nodes": g.graph.num_nodes,
        "rebuilt_graph_differs": g.mismatches[:12],
        "differences": len(g.mismatches),
        "state_address": hex(model.param.data_ptr()),
        "loss": [struct_float(v) for v in got.values()],
        "reference": [struct_float(ref["losses"][str(s)]) for s in got],
    }
    print("R1 " + json.dumps(out), flush=True)
    del junk
    if equal != len(got) or not param_equal:
        raise SystemExit("R1: the LOADed replays differ from the saved run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["save", "load"])
    ap.add_argument("dir")
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--move", action="store_true")
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    if a.role == "save":
        os.makedirs(a.dir, exist_ok=True)
        run_save(a.dir)
    else:
        run_load(a.dir, a.shift, a.move)


if __name__ == "__main__":
    main()
