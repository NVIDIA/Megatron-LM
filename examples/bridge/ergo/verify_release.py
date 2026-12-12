# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Check the downloaded Ergo release against its local Git LFS manifest."""

import argparse
import hashlib
import json
import re
import socket
import subprocess
from pathlib import Path


def git_blob(directory: Path, revision: str, name: str) -> bytes:
    """Read the committed blob (an LFS pointer for large files)."""
    return subprocess.check_output(["git", "-C", directory, "show", f"{revision}:{name}"])


def release_manifest(directory: Path) -> tuple[dict, dict]:
    """Use stat only for LFS files until every file has its published size."""
    revision = subprocess.check_output(
        ["git", "-C", directory, "rev-parse", "HEAD"], text=True
    ).strip()
    index_name = "model.safetensors.index.json"
    weight_map = json.loads(git_blob(directory, revision, index_name))["weight_map"]
    shards = set(weight_map.values())
    filenames = shards | {
        index_name,
        "config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    }
    expected = {}
    incomplete = []
    for name in sorted(filenames):
        if Path(name).name != name:
            raise ValueError(f"Expected a release filename, got {name!r}")
        blob = git_blob(directory, revision, name)
        pointer = re.fullmatch(
            rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?",
            blob,
        )
        if name in shards and not pointer:
            raise ValueError(f"Missing LFS manifest entry for {name}")
        path = directory / name
        if pointer:
            digest, size = pointer.groups()
            expected[name] = {"sha256": digest.decode(), "bytes": int(size)}
            if not path.is_file() or path.stat().st_size != int(size):
                incomplete.append(name)
        elif not path.is_file() or path.read_bytes() != blob:
            incomplete.append(name)

    if incomplete:
        raise ValueError(
            f"{len(incomplete)} incomplete or modified release files: {', '.join(incomplete)}"
        )

    return {"revision": revision, "shards": len(shards), "tensors": len(weight_map)}, expected


def verify(
    directory: Path,
    hash_contents: bool = False,
    *,
    part: int | None = None,
    parts: int = 1,
    merge_parts: Path | None = None,
) -> dict:
    """Verify one slice, all files, or the complete set of workers' hash receipts."""
    if parts < 1 or (part is not None and not 0 <= part < parts):
        raise ValueError("Expected a positive part count and a zero-based part index below it")
    if part is not None and not hash_contents:
        raise ValueError("--part requires --hash-contents")
    if hash_contents and merge_parts is not None:
        raise ValueError("--merge-parts and --hash-contents are mutually exclusive")
    if parts > 1 and part is None and merge_parts is None:
        raise ValueError("--parts requires --part or --merge-parts")
    summary, expected = release_manifest(directory)
    # Assign the largest files first so the smaller files can even out node workloads.
    names = sorted(expected, key=lambda name: (-expected[name]["bytes"], name))
    if merge_parts is not None:
        receipts = []
        for i in range(parts):
            report = json.loads((merge_parts / f"part-{i}.json").read_text())
            if (
                any(report.get(k) != v for k, v in summary.items())
                or report.get("part") != i
                or report.get("parts") != parts
                or report.get("verified_files")
                != {name: expected[name] for name in names[i::parts]}
            ):
                raise ValueError(
                    f"Release verification receipt does not match this manifest: part {i}"
                )
            receipts.append(
                {"part": i, "node": report["node"], "verified_files": report["verified_files"]}
            )
        return {**summary, "sha256_verified": True, "partitions": receipts}

    if not hash_contents:
        return {**summary, "sha256_verified": False}
    selected = names if part is None else names[part::parts]
    for name in selected:
        with (directory / name).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected[name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    if part is None:
        return {**summary, "sha256_verified": True}
    return {
        **summary,
        "part": part,
        "parts": parts,
        "node": socket.gethostname(),
        "verified_files": {name: expected[name] for name in selected},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hash-contents", action="store_true", help="For final validation only")
    parser.add_argument("--part", type=int, help="Hash this zero-based partition of the LFS files")
    parser.add_argument("--parts", type=int, default=1, help="Total number of verification nodes")
    parser.add_argument(
        "--merge-parts", type=Path, help="Check all worker receipts against the pinned Git manifest"
    )
    args = parser.parse_args()
    try:
        report = verify(
            args.directory,
            args.hash_contents,
            part=args.part,
            parts=args.parts,
            merge_parts=args.merge_parts,
        )
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
