# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Whole-file lookahead for remote V3 Replay parts.

Each replay stream downloads its current part, and then its next one, into MSC's
cache in the background. A block is read from the cached file once that download has
finished, and with one ranged request until then, so reading never waits for a
download. MSC shares each download between the ranks of a node and bounds the cache's
disk use; a part it evicts before it is read falls back to ranged requests.
"""

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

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
        self._on_read: Callable[[], None] | None = None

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
        data = None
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
        if data is None:
            data = self.files.storage.read_range(name, offset, size)
        if self._on_read is not None and self.done():
            self._on_read()
        return data

    def close(self) -> None:
        """Drop a queued download; a running one still lands in MSC's cache."""
        self._on_read = None
        if self.future is not None:
            self.future.cancel()


class StreamParts:
    """A replay stream's current part and, once that is downloaded, its next one."""

    def __init__(self, files: PartFiles):
        self.files = files
        self.current: CachedPart | None = None
        self.upcoming: CachedPart | None = None

    def enter(
        self, part: dict, following: Callable[[], dict | None] | None = None
    ) -> CachedPart:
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
        self.current._on_read = (
            (lambda: self.prefetch(following)) if following is not None else None
        )
        self.current.start()
        if following is not None:
            self.prefetch(following)
        return self.current

    def prefetch(self, following: Callable[[], dict | None]) -> None:
        """Start downloading the next part once the current one is done."""
        if self.upcoming is None and self.current is not None and self.current.done():
            part = following()
            if part is not None:
                self.upcoming = CachedPart(self.files, part["path"], part["size"])
                self.upcoming.start()
                self.current._on_read = None

    def close(self) -> None:
        """Drop queued downloads."""
        for part in (self.current, self.upcoming):
            if part is not None:
                part.close()
