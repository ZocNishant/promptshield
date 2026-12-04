"""Publishing final outputs without ever replacing a file, and the output-folder lock.

Every final output (predictions, results, summaries, the image inventory, ...) goes through
``publish_no_clobber``. Every writer holds ``exclusive_lock`` on its output folder from before its
checks until it exits. Nothing here deletes, truncates or replaces anything but its own temp file
and its own lock.
"""

import contextlib
import datetime as dt
import errno
import os
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path


class HardLinkUnsupported(PermissionError):
    """The filesystem refuses hard links (EPERM), so no-clobber publishing can't work there.

    Seen on Google Drive's FUSE mount in Colab. There is deliberately no fallback (a rename or a
    plain write could replace an existing file): write to local disk and copy the folder after.
    """


class LockError(RuntimeError):
    """Another run holds (or left) the ``.lock`` of an output folder. CLIs map it to exit 2."""


def publish_no_clobber(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` only if nothing is there, so an existing file is never touched.

    Plain words: write the bytes to a hidden temp file next to the target, force them to disk,
    then hard-link the temp file to the final name. A hard link fails if the name already exists
    (a file, a symlink, even a dangling one), so whoever links first wins and everyone else gets
    FileExistsError. Then force the folder entry to disk and remove our own temp file.
    """
    path = Path(path)
    if path.is_symlink() or path.exists():  # checked first so nothing is created for nothing
        raise FileExistsError(f"{path} already exists; it is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)  # no clobber: raises FileExistsError if path exists
        except FileExistsError:
            raise FileExistsError(f"{path} already exists; it is never overwritten") from None
        except PermissionError as exc:
            if exc.errno != errno.EPERM:
                raise
            raise HardLinkUnsupported(
                errno.EPERM, f"cannot publish {path}: the filesystem refuses hard links (EPERM), which "
                f"no-clobber publishing needs (Google Drive's FUSE mount is one such filesystem); write "
                f"to local disk and copy the folder there afterwards") from exc
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        tmp.unlink(missing_ok=True)  # only our own temporary file


@contextlib.contextmanager
def exclusive_lock(folder: Path) -> Iterator[Path]:
    """Hold ``folder/.lock`` for the duration of the ``with`` block.

    Plain words: create the folder if needed, then create ``.lock`` with O_EXCL, which fails if
    any ``.lock`` already exists (a live run or a stale one from a crash). The lock records pid,
    host and start time so the human can tell whose it is. It is removed when the block ends,
    whether normally, by an exception or by Ctrl-C. A lock we didn't create is never removed.
    """
    folder = Path(folder)
    if folder.exists() and not folder.is_dir():
        raise LockError(f"{folder} is not a folder")
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".lock"
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise LockError(f"{lock} exists: another run is writing to {folder}, or a crashed run left it; "
                        f"remove it by hand once no run is using the folder") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid={os.getpid()} host={socket.gethostname()} "
                    f"started={dt.datetime.now(dt.UTC).isoformat()}\n")
            f.flush()
            os.fsync(f.fileno())
        yield lock
    finally:
        lock.unlink(missing_ok=True)
