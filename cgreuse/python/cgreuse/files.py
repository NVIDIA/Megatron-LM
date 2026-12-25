# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Files of an archive that only this process's user can read and change.

LOAD reads only directories and files that this process's user owns and that no one else (group
or others) can write: no one else can then add, replace or remove anything in an archive, nor
change what is in it (owned_dir(), read_owned()). SAVE makes its directories and files private,
readable by their owner only, whatever the umask (make_dirs(), create_file(), write_file()): an
archive holds the graph's memory, the input batch of the capture among it.
"""

import os
import stat


def make_dirs(path):
    """os.makedirs(path, exist_ok=True), each directory it makes private to its owner."""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        return
    make_dirs(os.path.dirname(path))
    try:
        os.mkdir(path, 0o700)  # the umask can only take bits away
    except FileExistsError:  # another rank made it
        if not os.path.isdir(path):
            raise


def create_file(path):
    """The file `path`, emptied and open for writing ("wb"), private to its owner."""
    f = os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600),
        "wb",
    )
    try:
        mode = stat.S_IMODE(os.fstat(f.fileno()).st_mode)
        if mode & 0o077:  # a file that was there before
            os.fchmod(f.fileno(), mode & ~0o077)
    except BaseException:
        f.close()
        raise
    return f


def write_file(path, data):
    with create_file(path) as f:
        f.write(data)


def _not_owned(st, path, kind):
    """Why `path` (os.stat result `st`) is no `kind` this process may trust, or None."""
    if not (stat.S_ISDIR if kind == "directory" else stat.S_ISREG)(st.st_mode):
        return f"cgreuse: {path} is not a {kind}"
    if st.st_uid != os.geteuid():
        return f"cgreuse: {path} belongs to user {st.st_uid}, not to this job's user {os.geteuid()}"
    if st.st_mode & 0o022:
        return (
            f"cgreuse: {path} can be written by its group or others (mode "
            f"{stat.S_IMODE(st.st_mode):o})"
        )
    return None


_owned_dirs = set()  # directories owned_dir() accepted


def owned_dir(path):
    """Raise PermissionError unless the directory `path` belongs to this process's user and no
    one else can write it."""
    key = os.path.abspath(path)
    if key not in _owned_dirs:
        problem = _not_owned(os.stat(path), path, "directory")
        if problem:
            raise PermissionError(problem)
        _owned_dirs.add(key)


def read_owned(path):
    """The bytes of the file `path`. PermissionError unless it belongs to this process's user and
    no one else can write it, nor the directory it is in (owned_dir()); a link is no file."""
    owned_dir(os.path.dirname(os.path.abspath(path)))
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as f:
        problem = _not_owned(os.fstat(f.fileno()), path, "file")  # the file read, not its name
        if problem:
            raise PermissionError(problem)
        return f.read()
