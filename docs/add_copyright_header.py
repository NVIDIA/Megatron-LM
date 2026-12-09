#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""One-off script to add NVIDIA copyright header to all .mdx files under docs/."""

from pathlib import Path

HEADER = """{/*
   Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

"""

def main():
    docs_dir = Path(__file__).resolve().parent
    already_has = "Copyright (c) 2022-2026, NVIDIA CORPORATION"
    count = 0
    for path in sorted(docs_dir.rglob("*.mdx")):
        content = path.read_text(encoding="utf-8")
        if already_has in content:
            continue
        frontmatter = ""
        if content.startswith("---\n"):
            metadata, delimiter, content = content.partition("\n---\n")
            if not delimiter:
                raise ValueError(f"Unclosed frontmatter in {path}")
            frontmatter = metadata + delimiter + "\n"
        new_content = frontmatter + HEADER + content
        path.write_text(new_content, encoding="utf-8")
        count += 1
        print(path.relative_to(docs_dir))
    print(f"\nUpdated {count} files.")

if __name__ == "__main__":
    main()
