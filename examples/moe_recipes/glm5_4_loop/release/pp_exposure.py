# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Measure NCCL SendRecv coverage in a single CUDA graph replay, from an Nsight SQLite export.

Examples:
  python pp_exposure.py rank0.sqlite rank64.sqlite --ddp-rs 4 3 --csv stages.csv
  python pp_exposure.py rank0.sqlite --graph 42 --correlation 817

No PyTorch or Nsight installation is needed. A graph invocation is selected by graph ID,
CUDA device and launch correlation ID. For multiple invocations supply explicit selectors.
All kernel, memcpy and memset intervals recorded on the same device contribute to coverage.
Only SendRecv kernels in the selected replay are counted as primary activity. The tool
does not infer which rank was late, wire time, or speedup from the amount of coverage.

By default the workload window spans the entire replay. Supply a verified count of trailing
FP32 DDP reduce-scatter launches per input file to remove the gradient synchronization tail.
This option is appropriate only when all such DDP launches occur after the model backward.
"""

import argparse
import csv
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Activity:
    start: int
    end: int
    family: str
    node: int
    name: str
    selected: bool


def kernel_family(name, selected=True):
    """Use distinct classes for transport and non-communication kernels."""
    if selected and name.startswith("ncclDevKernel_SendRecv"):
        return "p2p"
    if name.startswith(("ncclDevKernel_", "ncclKernel_", "nccl_ep_")):
        return "comm"
    return "operator"


def load(path, graph=None, device=None, correlation=None):
    """Read one graph, while retaining concurrent work on the same device."""
    uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            raise ValueError("No GPU kernel activity in the SQLite export")
        if "DIAGNOSTIC_EVENT" in tables:
            dropped = con.execute(
                "SELECT text FROM DIAGNOSTIC_EVENT WHERE text LIKE '%incomplete CUPTI events dropped:%'"
            )
            if any(re.search(r"dropped:\s*[1-9]", text) for text, in dropped):
                raise ValueError("CUPTI dropped incomplete GPU events")
        candidates = con.execute(
            "SELECT DISTINCT graphId,deviceId,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE graphId > 0 AND end > start"
        )
        keys = [
            k
            for k in candidates
            if all(t is None or t == v for t, v in zip((graph, device, correlation), k))
        ]
        if len(keys) != 1:
            raise ValueError(
                f"Expected one graph invocation, found {len(keys)}. Candidates: {keys[:8]}"
            )
        graph, device, correlation = keys[0]
        events = []
        names = dict(con.execute("SELECT id,value FROM StringIds"))
        sql = (
            "SELECT start,end,graphNodeId,shortName,graphId,correlationId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? AND end>start"
        )
        for a, b, node, key, gid, corr in con.execute(sql, (device,)):
            selected = gid == graph and corr == correlation
            name = names[key]
            events.append(Activity(a, b, kernel_family(name, selected), node, name, selected))
        for kind in ("MEMCPY", "MEMSET"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table not in tables:
                continue
            sql = f"SELECT start,end,graphNodeId,correlationId FROM {table} WHERE deviceId=? AND end>start"
            for a, b, node, corr in con.execute(sql, (device,)):
                events.append(
                    Activity(a, b, "memory", node, kind, bool(node and corr == correlation))
                )
    return events


def window(events, ddp_rs=0):
    """Time range starts at the first selected GPU node and ends at the last."""
    selected = [e for e in events if e.selected]
    start = min(e.start for e in selected)
    end = max(e.end for e in selected)
    cut = end
    if ddp_rs:
        rs = sorted(
            (e for e in selected if re.match(r"ncclDevKernel_ReduceScatter_(?:Sum_)?f32_", e.name)),
            key=lambda e: e.node,
        )
        if not 0 < ddp_rs <= len(rs):
            raise ValueError(f"Invalid DDP count {ddp_rs} for {len(rs)} FP32 reduce-scatters")
        cut = min(e.start for e in rs[-ddp_rs:])
        if any(e.end > cut for e in rs[:-ddp_rs]):
            raise ValueError(
                "Overlapping earlier FP32 reduce-scatter invalidates the tail assumption"
            )
        if any(e.end > cut for e in selected if e.family == "p2p"):
            raise ValueError("A SendRecv overlaps the proposed DDP tail")
    return start, cut, end


def intervals(events, start, end):
    """Yield half-open intervals and occupancy counts for the active GPU families."""
    edges = []
    for e in events:
        a, b = max(start, e.start), min(end, e.end)
        if a < b:
            edges.extend(((a, e.family, 1), (b, e.family, -1)))
    active = Counter()
    prev = start
    for t, name, delta in sorted(edges):
        if t > prev:
            yield prev, t, active
        active[name] += delta
        prev = t
    if prev < end:
        yield prev, end, active


def summarize(events, start, end, cut=None):
    """Split SendRecv union time into mutually exclusive occupancy classes."""
    cut = end if cut is None else cut
    if not start <= cut <= end:
        raise ValueError("Tail timestamp is outside the measured range")
    ns = defaultdict(int)
    ns["span"] = end - start
    ns["tail"] = end - cut
    count = sum(e.family == "p2p" and e.start < end and e.end > start for e in events)
    for a, b, active in intervals(events, start, end):
        dt = b - a
        pre = max(0, min(b, cut) - a)
        p, x, c, m = (active[k] for k in ("p2p", "operator", "comm", "memory"))
        if p:
            ns["raw"] += dt * p
            ns["union"] += dt
            ns["parallel_sendrecv"] += dt * (p > 1)
            if x:
                ns["with_operator"] += dt
            elif m:
                ns["with_memory"] += dt
            elif c:
                ns["with_comm_only"] += dt
            else:
                ns["exclusive"] += dt
                ns["pre_exclusive"] += pre
        if x or m or c:
            ns["workload"] += pre
            ns["operators"] += pre * bool(x)
        elif not p:
            ns["idle"] += dt
            ns["pre_idle"] += pre
    if ns["union"] != sum(
        ns[k] for k in ("with_operator", "with_memory", "with_comm_only", "exclusive")
    ):
        raise ArithmeticError("SendRecv occupancy did not reconcile")
    if end - start != ns["workload"] + ns["pre_exclusive"] + ns["pre_idle"] + ns["tail"]:
        raise ArithmeticError("Graph duration did not reconcile")
    fields = (
        "span",
        "raw",
        "union",
        "parallel_sendrecv",
        "exclusive",
        "with_operator",
        "with_comm_only",
        "with_memory",
        "idle",
        "tail",
        "workload",
        "operators",
        "pre_exclusive",
        "pre_idle",
    )
    return {"sendrecv_count": count, **{k + "_ms": ns[k] / 1e6 for k in fields}}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sqlite", type=Path, nargs="+")
    parser.add_argument(
        "--ddp-rs", type=int, nargs="+", help="Verified final DDP RS count for each file"
    )
    parser.add_argument("--device", type=int)
    parser.add_argument("--graph", type=int)
    parser.add_argument("--correlation", type=int)
    parser.add_argument("--csv", type=Path, help="Write CSV to this path instead of stdout")
    args = parser.parse_args()
    counts = args.ddp_rs or [0] * len(args.sqlite)
    if len(counts) != len(args.sqlite):
        parser.error("Pass exactly one --ddp-rs count per file")
    results = []
    for f, n in zip(args.sqlite, counts):
        events = load(f, args.graph, args.device, args.correlation)
        start, cut, end = window(events, n)
        results.append({"trace": str(f), **summarize(events, start, end, cut)})
    out = args.csv.open("w", newline="") if args.csv else sys.stdout
    try:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    finally:
        if args.csv:
            out.close()


if __name__ == "__main__":
    main()
