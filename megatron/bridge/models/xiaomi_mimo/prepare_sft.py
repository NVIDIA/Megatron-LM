# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Prepare a bounded, reproducible CoderForge sample for native THD SFT.

Run on the training cluster. Input is raw CoderForge parquet, never another
model's pretokenized data. Keep the source revision and trajectory IDs in the
result manifest. This small verification sample is not a convergence dataset.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from megatron.bridge.models.xiaomi_mimo.sft_tokenizer import XiaomiMiMoMaskedTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, nargs="+", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=131072)
    parser.add_argument("--packs", type=int, default=16)
    parser.add_argument("--alignment", type=int, default=16)
    parser.add_argument(
        "--longest-first",
        action="store_true",
        help="Stress long examples, ordered by raw message length",
    )
    args = parser.parse_args()
    if min(args.sequence_length, args.packs, args.alignment) < 1:
        raise ValueError("Lengths and counts must be positive")
    if args.sequence_length % args.alignment:
        raise ValueError("Pack length must be aligned")
    tokenizer = XiaomiMiMoMaskedTokenizer(args.tokenizer)
    packs, records, messages, entries = [], [], [], []
    physical = 0
    for source in args.parquet:
        table = pq.read_table(source)
        rows = table.to_pylist()
        if args.longest_first:
            rows.sort(key=lambda row: (-len(row["messages"]), row["trajectory_id"]))
        for batch_start in range(0, len(rows), 16):
            for row in rows[batch_start : batch_start + 16]:
                if row.get("reward") != 1:
                    continue
                conversation = row["messages"]
                if isinstance(conversation, str):
                    conversation = json.loads(conversation)
                if not conversation or conversation[0]["role"] != "system":
                    conversation.insert(0, {"role": "system", "content": ""})
                if any(m["role"] == "system" for m in conversation[1:]):
                    raise ValueError("A trajectory contains multiple system messages")
                tools = row.get("tools")
                if isinstance(tools, str):
                    tools = json.loads(tools)
                if tools:
                    conversation[0]["tools"] = tools
                tokens, targets = tokenizer.tokenize_conversation(conversation, True, False)
                remaining = args.sequence_length - physical
                retained = min(len(tokens), remaining)
                supervised = int((targets[1:retained] != -100).sum())
                # Do not end a pack with a fragment containing no learning targets.
                if not supervised:
                    continue
                entries.append(
                    {
                        "trajectory_id": row["trajectory_id"],
                        "source_file": source.name,
                        "license": row.get("license"),
                        "tokens": len(tokens),
                        "retained_tokens": retained,
                        "supervised_tokens": supervised,
                        "truncated": len(tokens) > remaining,
                    }
                )
                messages.extend(conversation)
                physical += min(
                    ((len(tokens) + args.alignment - 1) // args.alignment) * args.alignment,
                    remaining,
                )
                if physical == args.sequence_length:
                    packs.append({"messages": messages})
                    records.append(
                        {
                            "trajectories": entries,
                            "physical_tokens": physical,
                            "real_tokens": sum(e["retained_tokens"] for e in entries),
                            "supervised_tokens": sum(e["supervised_tokens"] for e in entries),
                            "longest_example": max(e["retained_tokens"] for e in entries),
                        }
                    )
                    messages, entries, physical = [], [], 0
                    if len(packs) == args.packs:
                        break
            if len(packs) == args.packs:
                break
        if len(packs) == args.packs:
            break
    if len(packs) != args.packs:
        raise ValueError(
            f"Only {len(packs)} complete packs; partial width {physical}, examples {len(entries)}; provide more raw shards"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    data = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packs)
    (args.output / "train.jsonl").write_text(data)
    (args.output / "tokenizer-metadata.json").write_text(
        json.dumps(
            {
                "library": "sft",
                "class_path": "megatron.bridge.models.xiaomi_mimo.sft_tokenizer",
                "class_name": "XiaomiMiMoSFTTokenizer",
            },
            indent=2,
        )
        + "\n"
    )
    manifest = {
        "dataset": "togethercomputer/CoderForge-Preview",
        "revision": args.source_revision,
        "selection": "reward=1, complete packs, no resampling",
        "longest_first": args.longest_first,
        "sequence_length": args.sequence_length,
        "alignment": args.alignment,
        "jsonl_sha256": hashlib.sha256(data.encode()).hexdigest(),
        "packs": records,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
