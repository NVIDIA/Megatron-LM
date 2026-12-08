# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Check the downloaded Ergo release against its local Git LFS manifest."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def git_blob(directory: Path, revision: str, name: str) -> bytes:
    """Read the committed blob (an LFS pointer for large files)."""
    return subprocess.check_output(["git", "-C", directory, "show", f"{revision}:{name}"])


def verify(directory: Path, hash_contents: bool = False) -> dict:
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
            expected[name] = digest.decode()
            if not path.is_file() or path.stat().st_size != int(size):
                incomplete.append(name)
        elif not path.is_file() or path.read_bytes() != blob:
            incomplete.append(name)

    if incomplete:
        raise ValueError(
            f"{len(incomplete)} incomplete or modified release files: {', '.join(incomplete)}"
        )

    if hash_contents:
        for name, digest in expected.items():
            with (directory / name).open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"SHA-256 mismatch: {name}")

    return {
        "revision": revision,
        "shards": len(shards),
        "tensors": len(weight_map),
        "sha256_verified": hash_contents,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hash-contents", action="store_true", help="For final validation only")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.directory, args.hash_contents), indent=2))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
