# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The archive's files (python/cgreuse/files.py), without a GPU: what SAVE makes only its owner
can read or write, whatever the umask; LOAD reads a file only if its user owns it and no one else
can write it, nor the directory it is in, and never through a link. Passes when the last line
reads "files: all checks passed".

    python tests/files_test.py   (from the cgreuse tree)
"""

import os
import stat
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "cgreuse")
)
import files  # noqa: E402 (the module alone: no torch)


def refused(fn, *args):
    try:
        fn(*args)
    except PermissionError:
        return True
    return False


def main():
    old = os.umask(0o002)  # a umask that leaves files writable by the group
    try:
        with tempfile.TemporaryDirectory() as top:
            os.chmod(top, 0o755)
            root = os.path.join(top, "archive")
            files.make_dirs(os.path.join(root, "training.1-ab.tmp", "rank0", "graph"))
            for d in ("", "training.1-ab.tmp", "training.1-ab.tmp/rank0"):
                mode = stat.S_IMODE(os.stat(os.path.join(root, d)).st_mode)
                assert mode == 0o700, (d, oct(mode))
            f = os.path.join(root, "training.1-ab.tmp", "rank0", "meta.json")
            files.write_file(f, b"{}")
            assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
            os.chmod(f, 0o666)  # there before, open to others: writing it fixes that
            files.write_file(f, b"{}")
            assert stat.S_IMODE(os.stat(f).st_mode) == 0o600 and files.read_owned(f) == b"{}"
            print("made with mode", oct(stat.S_IMODE(os.stat(f).st_mode)), "under umask 002")

            os.chmod(f, 0o664)  # the file writable by the group
            assert refused(files.read_owned, f)
            os.chmod(f, 0o644)
            files.read_owned(f)
            g = os.path.join(root, "g")
            files.make_dirs(g)
            files.write_file(os.path.join(g, "x"), b"x")
            os.chmod(g, 0o775)  # the directory writable by the group: its files are refused too
            assert refused(files.read_owned, os.path.join(g, "x"))
            assert refused(files.owned_dir, g)
            os.chmod(root, 0o777)  # (checked once per process: before anything in it is read)
            assert refused(files.owned_dir, root)
            os.chmod(root, 0o755)
            link = os.path.join(root, "link")
            os.symlink(f, link)
            try:
                files.read_owned(link)
            except OSError:  # O_NOFOLLOW: ELOOP
                pass
            else:
                raise AssertionError("read through a link")
            if os.geteuid() != 0:
                try:  # a directory of another user: the system's
                    files.owned_dir("/usr")
                except PermissionError as e:
                    print("refused:", e)
                else:
                    raise AssertionError("/usr accepted")
            print(
                "refused: group-writable file, group-writable directory, world-writable root, "
                "a link, another user's directory"
            )
    finally:
        os.umask(old)
    print("files: all checks passed")


if __name__ == "__main__":
    main()
