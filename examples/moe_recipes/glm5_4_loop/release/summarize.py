# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Summarize all 20 steady updates of a release recipe from an unedited log."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

if __package__:
    from .recipe import CONTEXTS, WORLD_SIZE
else:
    from recipe import CONTEXTS, WORLD_SIZE

# Valid forward and backward work per GPU at the reference GBS. Constants
# include the shared draft visits and trained selector. They exclude padding
# and recomputation. Only applicable to the fixed mock document distributions.
REFERENCE_TF = {"4k": 14366.089, "128k": 15487.783202778113, "1m": 18052.029776469375}
PACKED = re.compile(
    r"packed sequence stats iteration (\d+): tokens=(\S+) squared_lengths=(\S+) input_samples=(\S+)"
)
STEP = re.compile(r"\biteration\s+(\d+)/\s*(\d+)\s*\|")


def insert(store, i, value):
    """Allow duplicate rank output only when the records agree."""
    if store.setdefault(i, value) != value:
        raise ValueError(f"Conflicting records for update {i}. Use one log per invocation.")


def summarize(lines, context, *, world_size=WORLD_SIZE):
    """Infer GBS, validate token geometry and compute distribution and pooled rates."""
    if world_size != WORLD_SIZE and (context, world_size) != ("128k", 224):
        raise ValueError("The 224-GPU workload uses the 128K PP7 ring")
    times = {}
    sizes = {}
    batches = set()
    lengths = set()
    _, valid, reference_gbs, _, _ = CONTEXTS[context]
    for line in lines:
        if m := PACKED.search(line):
            insert(sizes, int(m[1]), tuple(float(x) for x in m.groups()[1:]))
        if not (m := STEP.search(line)):
            continue
        fields = {
            k.strip(): v.strip()
            for item in line[m.end() :].split('|')
            if ':' in item
            for k, v in [item.split(':', 1)]
        }
        if 'elapsed time per iteration (ms)' not in fields:
            continue
        i = int(m[1])
        lengths.add(int(m[2]))
        seconds = float(fields['elapsed time per iteration (ms)']) / 1000
        values = [float(fields[k]) for k in ['lm loss', 'grad norm', 'indexer loss']]
        if not all(map(math.isfinite, [seconds, *values])) or seconds <= 0:
            raise ValueError(f"Invalid update {i}")
        if any(
            float(fields[k]) != 0
            for k in ['number of nan iterations', 'number of skipped iterations']
        ):
            raise ValueError(f"Unhealthy update {i}")
        batches.add(int(fields['global batch size']))
        insert(times, i, seconds)
    if len(batches) != 1 or lengths not in ({32}, {33}):
        raise ValueError("Expected one release recipe with 32 or 33 updates")
    batch = batches.pop()
    if batch not in ((8, 16, 32) if context == "1m" else (reference_gbs,)):
        raise ValueError(f"Unexpected GBS {batch} at {context}")
    expected = set(range(1, lengths.pop() + 1))
    if set(times) != expected or set(sizes) != expected:
        raise ValueError("Missing update or packed sequence statistics")
    if any(row != (batch * valid, batch * valid**2, batch) for row in sizes.values()):
        raise ValueError("Document lengths differ from the fixed workload")
    seconds = [times[i] for i in range(13, 33)]
    work = REFERENCE_TF[context] * batch / reference_gbs * WORLD_SIZE / world_size
    tokens = batch * valid / world_size
    return dict(
        context=context,
        gbs=batch,
        world_size=world_size,
        valid_tokens_per_update=batch * valid,
        updates=20,
        median_s=statistics.median(seconds),
        mean_s=statistics.mean(seconds),
        median_useful_tf_per_gpu=statistics.median(work / t for t in seconds),
        pooled_useful_tf_per_gpu=work / statistics.mean(seconds),
        median_tokens_per_second_per_gpu=statistics.median(tokens / t for t in seconds),
        pooled_tokens_per_second_per_gpu=tokens / statistics.mean(seconds),
        median_valid_tokens_per_second=statistics.median(batch * valid / t for t in seconds),
        pooled_valid_tokens_per_second=batch * valid / statistics.mean(seconds),
        step_cv_pct=100 * statistics.pstdev(seconds) / statistics.mean(seconds),
        seconds_u13_to_u32=seconds,
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sequence", choices=CONTEXTS)
    cli.add_argument("log", type=Path)
    cli.add_argument("--world-size", type=int, choices=(224, 256), default=WORLD_SIZE)
    args = cli.parse_args()
    with args.log.open(errors="replace") as stream:
        totals = summarize(stream, args.sequence, world_size=args.world_size)
        print(json.dumps(totals, indent=2, allow_nan=False))
