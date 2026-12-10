# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Select one CI launch's share of the collected unit tests (tests/unit_tests/conftest.py).

Two splits compose, bucket shard first:

- Bucket shards. A recipe bucket with ``shards: N`` runs as N CI jobs, and job k runs with
  ``UNIT_TEST_BUCKET_SHARD="k/N"`` (tests/unit_tests/run_ci_test.sh). A test belongs to the
  shard its node id hashes to. That depends on the node id alone, not on the rank, the
  collection order or the other collected tests, so every rank of a launch keeps the same
  tests, a launch over Testmon's selected node ids keeps the same tests as a launch over the
  whole bucket, and the N jobs together run each test once.
- Packed shards. run_ci_test.sh can pack concurrent launches onto one runner with
  ``UNIT_TEST_SHARD="<index>/<count>"``; each keeps every count-th remaining test, starting
  at index. Every rank of a launch collects the same items in the same order, so the packed
  shards split the job's tests without overlap.

conftest.py runs pytest's "no tests collected" as a success, so each process of a bucket
shard's full or baseline run also records how many tests it kept, and run_ci_test.sh fails a
shard that kept none in any launch.
"""

import hashlib
import os
import re
import tempfile
from typing import List, Optional, Sequence, Tuple, TypeVar

Item = TypeVar("Item")

BUCKET_SHARD_PATTERN = re.compile(r"([1-9][0-9]*)/([1-9][0-9]*)")


def parse_bucket_shard(value: str) -> Optional[Tuple[int, int]]:
    """Parse a bucket shard written as ``"<k>/<N>"``.

    Args:
        value: The shard, numbered from 1 as in the CI job name, or an empty string for none.

    Returns:
        ``(k, N)``, or None when ``value`` is empty.

    Raises:
        ValueError: If ``value`` is not ``"<k>/<N>"`` with ``1 <= k <= N``.
    """
    if not value:
        return None
    match = BUCKET_SHARD_PATTERN.fullmatch(value)
    if match is None or int(match[1]) > int(match[2]):
        raise ValueError(f"invalid bucket shard {value!r}: expected '<k>/<N>' with 1 <= k <= N")
    return int(match[1]), int(match[2])


def bucket_shard_of(nodeid: str, count: int) -> int:
    """Return the bucket shard that owns a test.

    Args:
        nodeid: The pytest node id, relative to the rootdir.
        count: The number of shards of the bucket.

    Returns:
        A shard number from 1 to ``count``.
    """
    digest = hashlib.sha256(nodeid.encode()).digest()
    return int.from_bytes(digest[:8], "big") % count + 1


def select_bucket_shard(items: Sequence[Item], value: str) -> List[Item]:
    """Keep the items of one bucket shard, in collection order.

    Args:
        items: Collected pytest items, or any objects with a ``nodeid`` attribute.
        value: The shard as ``"<k>/<N>"``, or an empty string to keep every item.

    Returns:
        The items whose node id belongs to shard k; every item when ``value`` is empty.
    """
    shard = parse_bucket_shard(value)
    if shard is None:
        return list(items)
    number, count = shard
    return [item for item in items if bucket_shard_of(item.nodeid, count) == number]


def select_packed_shard(items: Sequence[Item], value: str) -> List[Item]:
    """Keep one packed launch's share of the items, by position.

    Args:
        items: The items in collection order, which every rank of the launch shares.
        value: ``"<index>/<count>"``, or an empty string to keep every item.

    Returns:
        Every count-th item starting at index; every item when ``value`` is empty.
    """
    if not value:
        return list(items)
    index, count = (int(part) for part in value.split("/"))
    return [item for position, item in enumerate(items) if position % count == index]


def record_kept_tests(directory: str, kept: int) -> None:
    """Record how many tests this pytest process kept, for run_ci_test.sh's empty-shard check.

    Args:
        directory: ``UNIT_TEST_BUCKET_SHARD_RECORDS``, a directory run_ci_test.sh creates for a
            bucket shard's full or baseline run, or an empty string to record nothing.
        kept: The number of tests the process kept after deselection.
    """
    if not directory:
        return
    descriptor, _ = tempfile.mkstemp(prefix="kept-", dir=directory)
    with os.fdopen(descriptor, "w") as record:
        record.write(f"{kept}\n")


def keep_shards(config, items: List[Item], bucket_shard: str, packed_shard: str) -> None:
    """Deselect, in place, the items outside this job's bucket shard and launch's packed shard.

    Args:
        config: The pytest config, whose ``pytest_deselected`` hook reports dropped items.
        items: The collected items; the kept ones remain, in collection order.
        bucket_shard: ``UNIT_TEST_BUCKET_SHARD`` (``"<k>/<N>"``), or an empty string.
        packed_shard: ``UNIT_TEST_SHARD`` (``"<index>/<count>"``), or an empty string.
    """
    kept = select_packed_shard(select_bucket_shard(items, bucket_shard), packed_shard)
    if len(kept) == len(items):
        return
    kept_ids = {id(item) for item in kept}
    config.hook.pytest_deselected(items=[item for item in items if id(item) not in kept_ids])
    items[:] = kept
