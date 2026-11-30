# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Prepare immutable events-v1 or UCI household power observations."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

from examples.timeseries.data import _fsync_dir, _link, digest, json_bytes, publish
from megatron.temporal_data.schema import (
    COLUMN_TYPES,
    ChannelSpec,
    EventBatch,
    SchemaError,
    Window,
    int64,
    validate_registry,
)

UCI_ARCHIVE = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
UCI_MEMBER = "4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7"
UCI_SLICE = "b584323c37ff184edd0c501613e6c92a2d66996c3680b1e517ab0095f207514d"
MINUTE = 60_000_000


def bit(value):
    """Parse an explicit wire boolean."""
    if value not in ("0", "1"):
        raise SchemaError(f"expected 0 or 1, got {value!r}")
    return value == "1"


def _number(raw, name):
    return int64(int(raw, 10), name)


def event_records(source, registry, windows):
    """Canonicalize per-record rows and coalesce only identical retransmissions."""
    channels = validate_registry(registry)
    owners = {w.record_key: (w.entity_id, w.encounter_id) for w in windows}
    rows = defaultdict(dict)
    with (source / "events.csv").open(newline="", encoding="utf8") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            key = (row["dataset_id"], row["record_id"])
            if owners.get(key) != (row["entity_id"], row["encounter_id"]):
                raise SchemaError(f"events.csv:{line}: record identity disagrees with window")
            cid = _number(row["channel_id"], "channel_id")
            if cid not in channels:
                raise SchemaError(f"events.csv:{line}: unknown channel {cid}")
            identity = (
                _number(row["event_time_us"], "event_time_us"),
                cid,
                _number(row["source_seq"], "source_seq"),
            )
            known = bit(row["available_time_known"])
            if known and not row["available_time_us"]:
                raise SchemaError(f"events.csv:{line}: missing known availability")
            tick = _number(row["available_time_us"], "available_time_us") if known else 0
            obs = bit(row["observed"])
            value = float(row["value"]) if obs else 0.0
            if (
                not math.isfinite(value)
                or abs(value) > np.finfo("float32").max
                or (channels[cid].kind == "binary" and value not in (0.0, 1.0))
            ):
                raise SchemaError(f"events.csv:{line}: invalid observed value")
            flags = registry["flags"]
            fk = tuple(bit(row[f"flag_known.{f}"]) for f in flags)
            fv = tuple(bit(row[f"flag_value.{f}"]) and k for f, k in zip(flags, fk))
            payload = (tick, known, obs, value, fk, fv)
            if rows[key].setdefault(identity, payload) != payload:
                raise SchemaError(f"events.csv:{line}: conflicting event {key}, {identity}")
    for key in sorted(owners):
        ordered = [(*ident, *p) for ident, p in sorted(rows.pop(key, {}).items())]
        columns = {}
        for i, (name, dtype) in enumerate(COLUMN_TYPES.items()):
            col = np.array([r[i] for r in ordered], dtype=dtype)
            if name.startswith("flag_"):
                col = col.reshape(len(ordered), len(registry["flags"]))
            columns[name] = col
        yield key, EventBatch(**columns)


def prepare_events(source, output):
    """Read the neutral interchange from a directory and publish its immutable manifest."""
    registry = json.loads((source / "registry.json").read_text())
    with (source / "windows.jsonl").open() as stream:
        windows = [Window(**json.loads(row)) for row in stream]
    availability = []
    if (source / "availability.csv").exists():
        with (source / "availability.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                availability.append(
                    [
                        row["dataset_id"],
                        row["record_id"],
                        int(row["channel_id"]),
                        int(row["start_us"]),
                        int(row["end_us"]),
                        int(row["issued_us"]) if row["issued_us"] else None,
                        int(row["source_seq"]),
                        row["state"],
                    ]
                )
    splits_path = source / "splits.json"
    splits = json.loads(splits_path.read_bytes()) if splits_path.exists() else {"mode": "entity"}
    return publish(
        output,
        registry,
        windows,
        event_records(source, registry, windows),
        splits=splits,
        availability=availability,
    )


def _uci_slice(archive):
    if digest(archive) != UCI_ARCHIVE:
        raise SchemaError("UCI archive digest mismatch")
    first = datetime(2007, 4, 23)
    dates = {
        (f"{d.day}/{d.month}/{d.year}").encode()
        for d in (first + timedelta(days=i) for i in range(14))
    }
    member, excerpt = hashlib.sha256(), hashlib.sha256()
    values = []
    with ZipFile(archive) as z, z.open("household_power_consumption.txt") as stream:
        header = next(stream)
        member.update(header)
        excerpt.update(header)
        names = header.decode("ascii").strip().split(";")[2:]
        for raw in stream:
            member.update(raw)
            if raw.partition(b";")[0] not in dates:
                continue
            excerpt.update(raw)
            date, time, *cells = raw.rstrip(b"\r\n").split(b";")
            stamp = datetime.strptime((date + b" " + time).decode(), "%d/%m/%Y %H:%M:%S")
            if stamp != first + timedelta(minutes=len(values)):
                raise SchemaError("UCI excerpt clock is not the pinned minute timeline")
            values.append([np.nan if c in (b"", b"?") else float(c) for c in cells])
    if member.hexdigest() != UCI_MEMBER or excerpt.hexdigest() != UCI_SLICE:
        raise SchemaError("UCI member or excerpt digest mismatch")
    return names, np.asarray(values, dtype="<f4")


def prepare_uci(source, output, irregular=False):
    """Convert the attributed April–May 2007 excerpt, including the separate forecast labels."""
    archive = source / "household_power_consumption.zip" if source.is_dir() else source
    names, raw = _uci_slice(archive)
    units = ["kW", "kW", "V", "A", "Wh", "Wh", "Wh", "1"]
    names.append("Sub_metering_2_positive")
    channels = [
        ChannelSpec(
            i,
            0,
            name,
            units[i],
            "binary" if i == 7 else "continuous",
            "event",
            "target",
            str(5 if i == 7 else i),
            "household-meter",
        )
        for i, name in enumerate(names)
    ]
    registry = {
        "major": 1,
        "minor": 0,
        "time_unit": "us",
        "canonical_units": sorted(set(units)),
        "flags": [],
        "channels": [asdict(c) for c in channels],
    }
    minute, cid = np.indices((len(raw), len(names)), dtype="<i8")
    keep = np.ones(cid.shape, dtype=bool)
    if irregular:
        keep &= ((cid != 2) | np.isin(minute % 7, (0, 1, 4))) & ((cid != 4) | (minute % 11 == 0))
    binary = np.where(np.isfinite(raw[:, 5]), raw[:, 5] > 0, np.nan)
    value = np.column_stack((raw, binary)).astype("<f4")[keep]
    minute, cid = minute[keep], cid[keep]
    t = minute * MINUTE
    observed = np.isfinite(value)
    flags = np.empty((len(t), 0), dtype=bool)
    events = EventBatch(
        t,
        cid,
        minute,
        t,
        np.ones(len(t), dtype=bool),
        observed,
        np.where(observed, value, 0),
        flags,
        flags,
    )
    bounds = (0, 10080, 14400, 20160)
    windows, labels, summary, intervals = [], [], {}, {}
    for split, lo, hi in zip(("train", "validation", "test"), bounds, bounds[1:]):
        intervals[split] = [lo * MINUTE, hi * MINUTE]
        count = supported = labelled = 0
        for start in range(lo, hi - 69, 64):
            b = start + 64
            w = Window(
                "uci-235",
                "household",
                "",
                "meter",
                f"{split}-{start}",
                start * MINUTE,
                b * MINUTE,
                b * MINUTE,
                split,
            )
            windows.append(w)
            y = float(raw[b + 5, 0])
            valid = math.isfinite(y)
            labels.append(
                {
                    "window_id": w.window_id,
                    "origin_us": w.origin_us,
                    "target_id": 0,
                    "horizon_us": 5 * MINUTE,
                    "label_valid": valid,
                    "value": y if valid else 0.0,
                }
            )
            labelled += valid
            count += 1
            supported += int(np.isfinite(raw[start:b, 0]).reshape(16, 4).any(axis=1).sum() >= 2)
        summary[split] = {
            "rows": hi - lo,
            "missing_rows": int(np.isnan(raw[lo:hi]).any(axis=1).sum()),
            "windows": count,
            "eligible_histories": supported,
            "eligible_labels": labelled,
        }
    provenance = {
        "source": "https://doi.org/10.24432/C58K54",
        "creators": ["Georges Hebrail", "Alice Berard"],
        "license": "CC BY 4.0",
        "archive_sha256": UCI_ARCHIVE,
        "member_sha256": UCI_MEMBER,
        "slice_sha256": UCI_SLICE,
        "irregular": irregular,
        "clock": "elapsed microseconds from 2007-04-23 00:00 local civil time",
        "availability": "assumed at acquisition for this engineering fixture",
        "summary": summary,
    }
    manifest = publish(
        output,
        registry,
        windows,
        [(("uci-235", "meter"), events)],
        splits={"mode": "chronological", "intervals": intervals},
        provenance=provenance,
    )
    with NamedTemporaryFile(dir=output) as temp:
        temp.write(
            json_bytes({"manifest_sha256": digest(manifest), "task": "forecast", "labels": labels})
        )
        temp.flush()
        os.fsync(temp.fileno())
        _link(Path(temp.name), output / "labels.json", digest(temp.name))
        _fsync_dir(output)
    return manifest


def main():
    """Command-line entry for the two public formats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-format", choices=("uci-household", "events-v1"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--irregular", action="store_true", help="Apply the UCI multirate profile")
    args = parser.parse_args()
    if args.source_format == "uci-household":
        path = prepare_uci(args.source, args.output, args.irregular)
    else:
        if args.irregular:
            parser.error("--irregular requires uci-household")
        path = prepare_events(args.source, args.output)
    print(f"{digest(path)}  {path}")


if __name__ == "__main__":
    main()
