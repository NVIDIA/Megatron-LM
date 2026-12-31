#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the selected MLM conversion worker without installing standalone Bridge."""

import json
import logging
import os
import runpy
import sys
from pathlib import Path

import bridge_source

LOGGER = logging.getLogger(__name__)


def run_conversion(
    arguments: list[str],
    *,
    root: Path = Path("/opt/Megatron-LM"),
    scripts: Path = Path("/opt/Megatron-Bridge"),
    marker: Path = Path("/opt/NeMo-FW/bridge_source.json"),
    environ: dict[str, str] | None = None,
) -> None:
    """Verify the image source before and after its native conversion worker."""
    env = os.environ if environ is None else environ
    if env.get("BRIDGE_SOURCE_MODE", "legacy") != "mcore":
        raise ValueError("The MLM image dispatcher requires BRIDGE_SOURCE_MODE=mcore")
    image_report = json.loads(marker.read_text())
    target = root / "examples/bridge/conversion/run_conversion.py"
    if not target.is_file():
        raise ValueError(f"Missing native MLM conversion worker: {target}")
    expected = (
        root,
        env.get("MCORE_PIPELINE_SHA", env.get("MCORE_SHA", "")),
        env.get("MCORE_REF", ""),
        scripts,
        env.get("MEGATRON_BRIDGE_PIPELINE_SHA", env.get("MBRIDGE_SHA", "")),
    )
    before = bridge_source.verify(*expected)
    if before != image_report:
        raise ValueError("The requested conversion source differs from the built image")
    LOGGER.info("BRIDGE_SOURCE_JSON=%s", json.dumps(before, sort_keys=True))
    previous_argv, previous_path = sys.argv, sys.path[:]
    try:
        sys.argv = [str(target), *arguments]
        sys.path.insert(0, str(target.parent))
        runpy.run_path(str(target), run_name="__main__")
    finally:
        sys.argv = previous_argv
        sys.path[:] = previous_path
    after = bridge_source.verify(*expected)
    if after != before:
        raise ValueError("Conversion changed the selected Bridge source")
    LOGGER.info("BRIDGE_SOURCE_JSON=%s", json.dumps(after, sort_keys=True))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_conversion(sys.argv[1:])
