# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""NCCL inside a persisted graph. A training step on 4 GPUs with tensor, data and expert
parallelism is captured in one set of processes (SAVE) and LOADed in new ones; losses and
parameters are compared bit for bit on every rank. No Megatron.

Ranks 0-3: TP groups {0,1} {2,3}, DP groups {0,2} {1,3}, the expert layer over all four.
The step, per rank:
  - a column-parallel linear (D -> H/2), GELU, dropout, a row-parallel linear (H/2 -> D) whose
    partial sums are all-reduced over TP; in backward the input gradient is all-reduced over TP;
  - an expert layer: tokens all-to-all over the four ranks, one expert per rank, and back (the
    same in backward);
  - a ring: each rank sends its mean activation to the next rank (batch_isend_irecv, a grouped
    send and receive), the reverse in backward;
  - cross entropy, backward into flat gradient buffers;
  - the global gradient norm (an all-reduce of one number) scales the update;
  - dense gradients reduce-scattered over DP with a pre-multiplied sum (1/DP), momentum SGD on the
    shard, the parameters all-gathered over DP in place; expert weights updated locally.

  save: steps 1-3 eager, step 4 captured and replayed, the archive written; steps 5-6 replayed
        and a checkpoint written; steps 7-12 replayed (the reference).
  load: the state from the checkpoint, the graph from the archive (its NCCL calls issued again on
        this process's communicators), steps 7-12, compared with the reference.

usage (libcgreuse_hook.so preloaded; CGREUSE_WINDOW=0 for save, 1 for load):
  torchrun --nproc_per_node=4 r2_multi_gpu.py save|load <dir>
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cgreuse  # noqa: E402
from cgreuse import hook  # noqa: E402

D, H, C, B, DX = 1024, 4096, 1024, 256, 1024
TPS, DPS = 2, 2
NDENSE = 8 << 20  # flat dense buffer: 32 MiB of float32
SHARD = NDENSE // DPS
NEXP = 3 << 20  # flat expert buffer: 12 MiB, so it has an allocation of its own
LR, MOMENTUM, P_DROP = 0.05, 0.9, 0.1
CAPTURE_STEP, CKPT_STEP, LAST_STEP = 4, 6, 12
DENSE = [
    ("w1", (H // TPS, D)),
    ("b1", (H // TPS,)),
    ("w2", (D, H // TPS)),
    ("b2", (D,)),
    ("w3", (C, D)),
]
EXPERT = [("e1", (DX, D)), ("e2", (D, DX))]

RANK = WORLD = TP_RANK = DP_RANK = 0
TP = DP = None


def views(flat, layout):
    out, at = {}, 0
    for name, shape in layout:
        n = math.prod(shape)
        out[name] = flat[at : at + n].view(shape)
        at += n
    return out


def setup():
    global RANK, WORLD, TP_RANK, DP_RANK, TP, DP
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    RANK, WORLD = dist.get_rank(), dist.get_world_size()
    assert WORLD == TPS * DPS
    TP_RANK, DP_RANK = RANK % TPS, RANK // TPS
    for ranks in ([0, 1], [2, 3]):
        g = dist.new_group(ranks)
        if RANK in ranks:
            TP = g
    for ranks in ([0, 2], [1, 3]):
        g = dist.new_group(ranks)
        if RANK in ranks:
            DP = g
    # Every group's communicator exists from here on (a fixed point at startup).
    for g in (None, TP, DP):
        dist.all_reduce(torch.zeros(1, device="cuda"), group=g)
    torch.cuda.synchronize()


class CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        g = g.clone()
        dist.all_reduce(g, group=TP)
        return g


class ReduceFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x, group=TP)
        return x

    @staticmethod
    def backward(ctx, g):
        return g


def all_to_all(x):
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x.contiguous())
    return out


class AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return all_to_all(x)

    @staticmethod
    def backward(ctx, g):
        return all_to_all(g)


def ring(x, step):
    out = torch.empty_like(x)
    ops = [
        dist.P2POp(dist.isend, x.contiguous(), (RANK + step) % WORLD),
        dist.P2POp(dist.irecv, out, (RANK - step) % WORLD),
    ]
    for w in dist.batch_isend_irecv(ops):
        w.wait()
    return out


class Ring(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return ring(x, 1)

    @staticmethod
    def backward(ctx, g):
        return ring(g, -1)


class Model:
    def __init__(self):
        # The state, allocated before anything else of the model.
        self.param = torch.zeros(NDENSE, device="cuda")
        self.grad = torch.zeros(NDENSE, device="cuda")
        self.gshard = torch.zeros(SHARD, device="cuda")
        self.mom = torch.zeros(SHARD, device="cuda")
        self.expert = torch.zeros(NEXP, device="cuda")
        self.egrad = torch.zeros(NEXP, device="cuda")
        self.emom = torch.zeros(NEXP, device="cuda")
        self.w = {}
        for flat, gflat, layout in (
            (self.param, self.grad, DENSE),
            (self.expert, self.egrad, EXPERT),
        ):
            p, g = views(flat, layout), views(gflat, layout)
            for name in p:
                leaf = p[name].detach().requires_grad_()
                leaf.grad = g[name]
                self.w[name] = leaf

    def init(self):
        # Dense shards are the same on both DP replicas of a TP rank; each expert is its own.
        dense, expert = torch.zeros(NDENSE), torch.zeros(NEXP)
        g = torch.Generator().manual_seed(100 + TP_RANK)
        for name, v in views(dense, DENSE).items():
            if name[0] == "w":
                v.normal_(0.0, 0.02, generator=g)
        g = torch.Generator().manual_seed(200 + RANK)
        for v in views(expert, EXPERT).values():
            v.normal_(0.0, 0.02, generator=g)
        self.param.copy_(dense)
        self.expert.copy_(expert)

    def state(self):
        return {
            "param": self.param,
            "grad": self.grad,
            "gshard": self.gshard,
            "mom": self.mom,
            "expert": self.expert,
            "egrad": self.egrad,
            "emom": self.emom,
        }

    def step(self, x, labels, loss_out):
        w = self.w
        self.grad.zero_()
        self.egrad.zero_()
        h = F.linear(CopyToTP.apply(x), w["w1"], w["b1"])
        h = F.dropout(F.gelu(h), P_DROP, training=True)
        y = ReduceFromTP.apply(F.linear(h, w["w2"])) + w["b2"]
        z = AllToAll.apply(y)
        z = F.linear(F.gelu(F.linear(z, w["e1"])), w["e2"])
        y = y + AllToAll.apply(z)
        y = y + Ring.apply(y.mean(0))
        loss = F.cross_entropy(F.linear(y, w["w3"]), labels)
        loss.backward()
        sq = (self.grad.square().sum() + self.egrad.square().sum()).reshape(1)
        dist.all_reduce(sq)
        scale = torch.clamp(1.0 / (sq.sqrt() + 1e-6), max=1.0)
        dist.reduce_scatter_tensor(
            self.gshard, self.grad, op=dist._make_nccl_premul_sum(1.0 / DPS), group=DP
        )
        self.gshard.mul_(scale)
        self.mom.mul_(MOMENTUM).add_(self.gshard)
        shard = self.param[DP_RANK * SHARD : (DP_RANK + 1) * SHARD]
        shard.add_(self.mom, alpha=-LR)
        dist.all_gather_into_tensor(self.param, shard, group=DP)
        self.egrad.mul_(scale)
        self.emom.mul_(MOMENTUM).add_(self.egrad)
        self.expert.add_(self.emom, alpha=-LR)
        loss_out.copy_(loss.detach())


def feed(step, x, labels):
    g = torch.Generator().manual_seed(1000 + 10 * step + DP_RANK)
    x.copy_(torch.randn(B, D, generator=g))
    labels.copy_(torch.randint(0, C, (B,), generator=g))


def bits(t):
    return t.view(torch.int32).item()


def as_float(b):
    return torch.tensor([b], dtype=torch.int32).view(torch.float32).item()


def digest(*ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_save(d):
    torch.manual_seed(1234 + RANK)
    model = Model()
    hook.require()
    model.init()
    x = torch.empty(B, D, device="cuda")
    labels = torch.empty(B, dtype=torch.long, device="cuda")
    loss = torch.zeros((), device="cuda")
    gen = torch.cuda.default_generators[torch.cuda.current_device()]
    losses = {}

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for step in range(1, CAPTURE_STEP):
            feed(step, x, labels)
            model.step(x, labels, loss)
            losses[step] = bits(loss)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()

    torch.cuda.empty_cache()
    before = {b for b, _ in hook.allocations()}
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=s, capture_error_mode="thread_local"):
        model.step(x, labels, loss)
        rng = cgreuse.capture_rng({"default": gen}, s)
    pool = [b for b, _ in hook.allocations() if b not in before]
    graph.instantiate()

    feed(CAPTURE_STEP, x, labels)
    graph.replay()
    torch.cuda.synchronize()
    losses[CAPTURE_STEP] = bits(loss)

    t0 = time.perf_counter()
    summary = cgreuse.save(
        os.path.join(d, f"archive_r{RANK}"),
        graph,
        state=model.state(),
        io={"x": x, "labels": labels, "loss": loss},
        pool=pool,
        rng=rng,
    )
    save_seconds = time.perf_counter() - t0

    for step in range(CAPTURE_STEP + 1, LAST_STEP + 1):
        feed(step, x, labels)
        graph.replay()
        losses[step] = bits(loss)
        if step == CKPT_STEP:
            torch.save(
                {k: v.cpu() for k, v in model.state().items()}
                | {"rng": torch.cuda.get_rng_state()},
                os.path.join(d, f"ckpt_r{RANK}.pt"),
            )
    ref = {
        "losses": {str(k): v for k, v in losses.items()},
        "state_sha256": digest(model.param, model.expert, model.mom, model.emom),
        "summary": summary,
    }
    with open(os.path.join(d, f"reference_r{RANK}.json"), "w") as f:
        json.dump(ref, f, indent=1)
    print(
        "R2 "
        + json.dumps(
            {
                "role": "save",
                "rank": RANK,
                "save_seconds": round(save_seconds, 3),
                "nodes": summary["nodes"],
                "nccl_calls": summary["nccl_calls"],
                "allocations": summary["allocations"],
                "outside_window": len(summary["addresses_outside_window"]),
                "loss_1_12": [round(as_float(v), 6) for v in losses.values()],
            }
        ),
        flush=True,
    )


def run_load(d):
    with open(os.path.join(d, f"reference_r{RANK}.json")) as f:
        ref = json.load(f)
    model = Model()
    hook.require()
    ckpt = torch.load(os.path.join(d, f"ckpt_r{RANK}.pt"))
    for k, v in model.state().items():
        v.copy_(ckpt[k])
    torch.cuda.set_rng_state(ckpt["rng"])
    dist.barrier()
    t0 = time.perf_counter()
    g = cgreuse.load(os.path.join(d, f"archive_r{RANK}"), state=model.state(), verify=True)
    load_seconds = time.perf_counter() - t0
    x, labels, loss = g.tensor("x"), g.tensor("labels"), g.tensor("loss")
    got = {}
    for step in range(CKPT_STEP + 1, LAST_STEP + 1):
        feed(step, x, labels)
        g.replay()
        got[step] = bits(loss)
    equal = sum(got[s] == ref["losses"][str(s)] for s in got)
    state_equal = digest(model.param, model.expert, model.mom, model.emom) == ref["state_sha256"]
    flat, child = g.graph.unit_counts
    print(
        "R2 "
        + json.dumps(
            {
                "role": "load",
                "rank": RANK,
                "losses_bitwise_equal": f"{equal}/{len(got)}",
                "final_state_equal": state_equal,
                "load_seconds": round(load_seconds, 3),
                "load_breakdown": g.seconds,
                "nccl_units": {"plain kernel": flat, "child graph": child},
                "nccl_choices": {k: v for k, v in g.nccl.items() if k != "differences"},
                "nccl_differences": g.nccl["differences"][:2],
                "rebuilt_graph_differs": g.mismatches[:8],
                "loss": [round(as_float(v), 6) for v in got.values()],
                "reference": [round(as_float(ref["losses"][str(s)]), 6) for s in got],
            }
        ),
        flush=True,
    )
    return equal == len(got) and state_equal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["save", "load"])
    ap.add_argument("dir")
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    setup()
    os.makedirs(a.dir, exist_ok=True)
    ok = True
    if a.role == "save":
        run_save(a.dir)
    else:
        ok = run_load(a.dir)
    # Every rank exits with the same status: one rank's differing replay fails them all.
    t = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    ok = bool(t.item())
    dist.barrier()
    dist.destroy_process_group()
    if not ok:
        raise SystemExit("R2: the LOADed replays differ from the saved run on some rank")


if __name__ == "__main__":
    main()
