#!/usr/bin/env python3
"""Resolve one platform's execution groups into the test paths they run.

The scope of a unit group lives in ``.flagcicd/project.yaml`` only, split into
``paths`` (what triggers the group) and ``test_targets`` (what it runs). A
platform config lists no groups: every logical group runs unless the platform
ignores the group's whole test scope through ``ignored_tests``. This script
turns the contract into the pytest paths handed to ``run_unit_groups.py``.

Group order follows the catalog, so the execution order has one owner.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import unit_group_routing


class ResolutionError(ValueError):
    """Raised when the platform declaration and the routing plan disagree."""


def resolve(
    catalog: unit_group_routing.Catalog,
    platform: unit_group_routing.PlatformUnit,
    expected: list[str] | None = None,
) -> list[dict[str, str]]:
    """Return the ``{"name", "path"}`` entries this platform must execute."""
    groups: dict[str, str] = {}
    for name, paths in unit_group_routing.execution_groups(catalog, platform).items():
        if not paths:
            raise ResolutionError(
                f"Platform {platform.name} group {name!r} resolves to no test path"
            )
        groups[name] = " ".join(paths)

    if expected:
        if len(set(expected)) != len(expected):
            raise ResolutionError("Expected unit groups must not contain duplicates")
        missing = sorted(set(expected) - set(groups))
        if missing:
            raise ResolutionError(
                "Expected unit groups are absent from the catalog execution groups: "
                + ", ".join(missing)
            )
        groups = {name: path for name, path in groups.items() if name in set(expected)}
        if not groups:
            raise ResolutionError("No configured unit group matches the routing plan")
    return [{"name": name, "path": path} for name, path in groups.items()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform-config", required=True)
    parser.add_argument("--project", default=".flagcicd/project.yaml")
    parser.add_argument(
        "--expected",
        default=os.environ.get("EXPECTED_UNIT_GROUPS", ""),
        help="JSON array of groups selected by the routing plan; empty means every group",
    )
    args = parser.parse_args()

    try:
        catalog = unit_group_routing.load_catalog(pathlib.Path(args.project))
        platform = unit_group_routing.load_platform(pathlib.Path(args.platform_config))
        expected = json.loads(args.expected) if args.expected else None
        if expected is not None and (
            not isinstance(expected, list)
            or any(not isinstance(name, str) or not name for name in expected)
        ):
            raise ResolutionError("expected unit groups must be a JSON array of non-empty strings")
        groups = resolve(catalog, platform, expected)
    except (unit_group_routing.CatalogError, ResolutionError, OSError, ValueError) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1

    print(json.dumps(groups, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
