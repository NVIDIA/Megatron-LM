# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Storage and flush publication for offline KD V3.

Both dump modes publish one directory per flush, named by its teacher iteration range:
``<kind>-<start>-<end>/`` (12-digit iterations; ``replay`` or ``chunk``) holds one
``part-<rank>.arrow`` per teacher DP writer and an ``index.json`` written only after
every part has been uploaded. A missing or corrupt part names the DP rank that wrote it.
"""

import glob
import importlib
import json
import os
import re
import shutil
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

REPLAY = "replay"
CHUNK = "chunk"
INDEX = "index.json"
_FLUSH_DIR = re.compile(r"^(replay|chunk)-(\d{12})-(\d{12})$")


def flush_dir(kind: str, start: int, end: int) -> str:
    """Name a flush directory by its teacher iteration range ``[start, end)``."""
    return f"{kind}-{start:012d}-{end:012d}"


def part_name(rank: int) -> str:
    """Name a teacher DP writer's part within its flush directory."""
    return f"part-{rank:06d}.arrow"


def parse_flush_dir(name: str, kind: str) -> tuple[int, int] | None:
    """Return the iteration range of a ``kind`` flush directory name, or None."""
    match = _FLUSH_DIR.fullmatch(name)
    if match is None or match[1] != kind:
        return None
    return int(match[2]), int(match[3])


class Storage:
    """Use local storage or Megatron's configured MSC backend."""

    def __init__(self, root: str):
        self.remote = root.startswith("msc://")
        if self.remote:
            self.root = "msc://" + re.sub(r"/+", "/", root[len("msc://") :]).rstrip("/")
        else:
            self.root = os.path.normpath(root)
        self.backend = None
        if self.remote:
            from megatron.core.msc_utils import MultiStorageClientFeature

            self.backend = MultiStorageClientFeature.import_package()

    def path(self, name: str) -> str:
        """Resolve a cache-relative filename."""
        return os.path.join(self.root, name)

    def open(self, name: str, mode: str = "rb", prefetch_file: bool = True) -> Any:
        """Open a cache object.

        ``prefetch_file`` is always passed to MSC so the job's MSC cache configuration
        cannot change how these reads fetch objects.
        """
        path = self.path(name)
        if self.remote:
            return self.backend.open(path, mode, prefetch_file=prefetch_file)
        return open(path, mode)

    def exists(self, name: str) -> bool:
        """Check whether a cache object exists."""
        return (
            self.backend.os.path.exists(self.path(name))
            if self.remote
            else os.path.exists(self.path(name))
        )

    def list(self, pattern: str) -> list[str]:
        """List fresh object names relative to the root; never cache a growing listing."""
        paths = (
            self.backend.glob(self.path(pattern)) if self.remote else glob.glob(self.path(pattern))
        )
        prefix = self.path("")
        relative = []
        for path in paths:
            raw = str(path)
            if self.remote:
                normalized = (
                    "msc://" + re.sub(r"/+", "/", raw[len("msc://") :])
                    if raw.startswith("msc://")
                    else raw
                )
                if not normalized.startswith(prefix):
                    raise ValueError(
                        f"Listed path {raw!r} does not match storage root {self.root!r}"
                    )
                relative.append(normalized[len(prefix) :])
            elif raw.startswith(prefix):
                relative.append(raw[len(prefix) :])
            else:
                relative.append(os.path.relpath(raw, self.root))
        return sorted(relative)

    def remove(self, name: str) -> None:
        """Delete an object."""
        if self.remote:
            self.backend.delete(self.path(name))
        else:
            os.unlink(self.path(name))

    def _client(self, name: str) -> tuple[Any, str]:
        return self.backend.resolve_storage_client(self.path(name))

    def size(self, name: str) -> int:
        """Return an object's size in bytes."""
        if not self.remote:
            return os.path.getsize(self.path(name))
        client, path = self._client(name)
        return int(client.info(path).content_length)

    def read(self, name: str) -> bytes:
        """Read a whole (small) object with one request."""
        with self.open(name) as stream:
            return stream.read()

    def read_range(self, name: str, offset: int, size: int) -> bytes:
        """Read ``size`` bytes at ``offset`` with exactly one request."""
        if not self.remote:
            with open(self.path(name), "rb") as stream:
                stream.seek(offset)
                data = stream.read(size)
        else:
            client, path = self._client(name)
            byte_range = importlib.import_module("multistorageclient.types").Range(
                offset=offset, size=size
            )
            data = client.read(path, byte_range=byte_range)
            data = data.to_bytes() if hasattr(data, "to_bytes") else bytes(data)
        if len(data) != size:
            raise IOError(f"Short ranged read from offline KD object {name}")
        return data

    def upload_file(self, name: str, source: str) -> None:
        """Upload a local file without staging its entire contents in Python memory."""
        if self.remote:
            self.backend.upload_file(self.path(name), source)
            return
        target = self.path(name)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        staged = f"{target}.{uuid.uuid4().hex}.tmp"
        try:
            shutil.copyfile(source, staged)
            os.replace(staged, target)
        finally:
            if os.path.exists(staged):
                os.unlink(staged)

    def write(self, name: str, data: bytes) -> None:
        """Write an object; local writes are staged and renamed into place."""
        if self.remote:
            with self.open(name, "wb") as stream:
                stream.write(data)
            return
        target = self.path(name)
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        staged = f"{name}.{uuid.uuid4().hex}.tmp"
        staged_path = self.path(staged)
        try:
            with self.open(staged, "wb") as stream:
                stream.write(data)
            os.replace(staged_path, target)
        except BaseException:
            try:
                os.unlink(staged_path)
            except OSError:
                pass
            raise


def flush_objects(storage: Storage, kind: str) -> list[str]:
    """List every object in ``kind`` flush directories, published or not (one listing)."""
    return storage.list(f"{kind}-*/*")


def object_spans(objects: list[str], kind: str) -> list[tuple[int, int]]:
    """Iteration ranges of the flush directories that hold any of ``objects``."""
    spans = {parse_flush_dir(path.split("/", 1)[0], kind) for path in objects if "/" in path}
    return sorted(span for span in spans if span is not None)


def published_spans(objects: list[str], kind: str) -> list[tuple[int, int]]:
    """Iteration ranges of published flushes (those with an index), checked for overlap."""
    spans = sorted(
        span
        for path in objects
        if path.count("/") == 1
        and path.endswith("/" + INDEX)
        and (span := parse_flush_dir(path.split("/", 1)[0], kind)) is not None
    )
    previous = 0
    for start, end in spans:
        if end <= start or start < previous:
            raise ValueError(
                f"Invalid or overlapping offline KD flush {flush_dir(kind, start, end)}"
            )
        previous = end
    return spans


def discard_range(
    storage: Storage, kind: str, objects: list[str], start: int, end: int
) -> list[tuple[int, int]]:
    """Unpublish and delete the flushes starting in ``[start, end)`` before rewriting them.

    Indexes go first, so an interrupted cleanup leaves only unpublished parts. Only this
    job's range is touched, so parallel dump jobs never interfere.
    """
    spans = [span for span in object_spans(objects, kind) if start <= span[0] < end]
    doomed = {flush_dir(kind, *span) for span in spans}
    victims = [path for path in objects if path.split("/", 1)[0] in doomed]
    for path in sorted(victims, key=lambda path: not path.endswith("/" + INDEX)):
        storage.remove(path)
    if not storage.remote:
        for directory in doomed:
            try:
                os.rmdir(storage.path(directory))
            except OSError:
                pass
    return spans


def read_group(storage: Storage, span: tuple[int, int]) -> dict[str, Any]:
    """Read and validate one published replay flush index with one GET.

    The index lists one part per teacher DP writer, in writer order, each split evenly
    per teacher iteration.
    """
    from .format.arrow import check_parts
    from .format.contract import validate_metadata

    name = f"{flush_dir(REPLAY, *span)}/{INDEX}"
    group = json.loads(storage.read(name))
    if group.get("group_version") != 1 or (
        group.get("start_iteration"),
        group.get("end_iteration"),
    ) != tuple(span):
        raise ValueError(f"Invalid replay flush index {name}")
    validate_metadata(group.get("settings") or {})
    rows = check_parts(group, name)
    writers, mbs = len(group["parts"]), group.get("writer_mbs")
    if type(mbs) is not int or mbs < 1:
        raise ValueError(f"Invalid replay writer layout in {name}")
    for writer, part in enumerate(group["parts"]):
        if part["path"] != part_name(writer):
            raise ValueError(f"Replay flush {name} lists part {part['path']} as writer {writer}")
    gbs = group["settings"]["contract"]["global_batch_size"]
    # Each teacher iteration splits evenly into the writers' microbatches.
    expected = (span[1] - span[0]) * gbs // writers
    if gbs % (writers * mbs) or any(count != expected for count in rows):
        raise ValueError(f"Replay flush {name} has the wrong number of samples per writer")
    return group


def read_meta(storage: Storage, span: tuple[int, int]) -> dict[str, Any]:
    """Read a replay flush's shared settings."""
    return read_group(storage, span)["settings"]


def has_legacy_tars(storage: Storage) -> bool:
    """Whether the directory holds V1/V2 tar dumps, which V3 never mixes with."""
    return bool(storage.list("*.tar"))


# ---------------------------------------------------------------------------
# Whole-file lookahead for remote replay parts
# ---------------------------------------------------------------------------

# Concurrent whole-file downloads per reader. A stream runs one at a time, so this only
# limits readers with many streams, whose remaining streams read ranges meanwhile.
WORKERS = 4


class PartFiles:
    """Download whole replay parts into MSC's cache for one reader's streams."""

    def __init__(self, storage: Any):
        self.storage = storage
        self.pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="offline-kd-v3-io")
        self.lock = threading.Lock()
        self.warned: set[str] = set()

    @classmethod
    def create(cls, storage: Any) -> "PartFiles | None":
        """Return a downloader for remote storage whose MSC profile has a cache, else None."""
        if not storage.remote:
            return None
        client, _ = storage._client("")
        # Without a cache, MSC would stage whole files in memory or temporary files.
        if getattr(client, "_cache_manager", None) is None:
            return None
        return cls(storage)

    def stream(self) -> "StreamParts":
        """Return the part tracker for one replay stream."""
        return StreamParts(self)

    def warn(self, kind: str, message: str) -> None:
        """Print each kind of warning once per reader."""
        with self.lock:
            if kind in self.warned:
                return
            self.warned.add(kind)
        print(f"WARNING: {message}", flush=True)

    def download(self, name: str, size: int) -> str | None:
        """Download a part into MSC's cache and return its local path, or None."""
        try:
            path = self.storage.path(name)
            with self.storage.backend.open(path, "rb", prefetch_file=True) as stream:
                local = stream.resolve_filesystem_path()
            if os.path.getsize(local) != size:
                raise IOError(f"the cached copy is not the indexed {size} bytes")
            return local
        except Exception as error:  # Ranged reads still work, and raise any real error.
            self.warn(
                "download",
                f"offline KD v3 could not download {name} whole ({error}); "
                "reading it with ranged requests",
            )
            return None

    def close(self) -> None:
        """Drop queued downloads; running ones finish into MSC's cache."""
        self.pool.shutdown(wait=False, cancel_futures=True)


class CachedPart:
    """One part's blocks, read from MSC's cached file when present and by range otherwise.

    It stands in for the storage of the blocks a replay stream yields for this part.
    """

    def __init__(self, files: PartFiles, name: str, size: int):
        self.files = files
        self.name = name
        self.size = size
        self.future: Future | None = None
        self.evicted = False

    def start(self) -> None:
        """Begin the background download, once."""
        if self.future is None:
            self.future = self.files.pool.submit(self.files.download, self.name, self.size)

    def done(self) -> bool:
        """Whether the download has finished, successfully or not."""
        return self.future is not None and self.future.done()

    def read_range(self, name: str, offset: int, size: int) -> bytes:
        """Read ``size`` bytes at ``offset``, locally once the whole part is cached."""
        local = None
        if not self.evicted and self.done() and not self.future.cancelled():
            local = self.future.result()
        if local is not None:
            try:
                fd = os.open(local, os.O_RDONLY)
            except FileNotFoundError:
                self.evicted = True
                self.files.warn(
                    "evicted",
                    "MSC evicted a downloaded offline KD v3 part before it was read; size "
                    "its cache for about two parts per teacher stream on each rank",
                )
            else:
                try:
                    data = os.pread(fd, size, offset)
                finally:
                    os.close(fd)
                if len(data) != size:
                    raise IOError(f"Short read from the cached copy of offline KD object {name}")
                return data
        return self.files.storage.read_range(name, offset, size)

    def close(self) -> None:
        """Drop a queued download; a running one still lands in MSC's cache."""
        if self.future is not None:
            self.future.cancel()


class StreamParts:
    """A replay stream's current part and, once that is downloaded, its next one."""

    def __init__(self, files: PartFiles):
        self.files = files
        self.current: CachedPart | None = None
        self.upcoming: CachedPart | None = None

    def enter(self, part: dict) -> CachedPart:
        """Move to ``part``, keeping its download if it was the upcoming part."""
        previous, upcoming = self.current, self.upcoming
        if upcoming is not None and upcoming.name == part["path"]:
            self.current = upcoming
        else:
            self.current = CachedPart(self.files, part["path"], part["size"])
            if upcoming is not None:
                upcoming.close()
        self.upcoming = None
        if previous is not None:
            previous.close()
        self.current.start()
        return self.current

    def prefetch(self, following: Callable[[], dict | None]) -> None:
        """Start downloading the next part once the current one is done."""
        if self.upcoming is None and self.current is not None and self.current.done():
            part = following()
            if part is not None:
                self.upcoming = CachedPart(self.files, part["path"], part["size"])
                self.upcoming.start()

    def close(self) -> None:
        """Drop queued downloads."""
        for part in (self.current, self.upcoming):
            if part is not None:
                part.close()
