"""Atomic sibling-file replacement shared by source and analysis artifacts."""

import os
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
elif sys.platform == "emscripten":
    from quivers._worker_lock import worker_lock
else:
    import fcntl


@contextmanager
def atomic_output(target: Path, *, source_mode: int | None = None) -> Iterator[Path]:
    """Yield a sibling staging path, then sync and atomically replace its target.

    Parameters
    ----------
    target : Path
        Final destination; parent directories are created as needed.
    source_mode : int or None
        Permission bits for a new file. Existing destination permissions prevail.

    Yields
    ------
    Path
        Unique temporary sibling, removed if writing or replacement fails.

    Raises
    ------
    OSError
        If staging, file synchronization, or replacement fails. Directory
        synchronization is best effort where the platform does not support it.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb+") as stream:
            os.fsync(stream.fileno())
        if target.exists():
            os.chmod(temporary, stat.S_IMODE(target.stat().st_mode))
        elif source_mode is not None:
            os.chmod(temporary, stat.S_IMODE(source_mode))
        os.replace(temporary, target)
        try:
            directory = os.open(target.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            try:
                os.fsync(directory)
            except OSError:
                pass
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Hold an advisory lock across processes until this context exits."""
    with lock_path.open("a+b") as stream:
        if sys.platform == "win32":
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        elif sys.platform == "emscripten":
            with worker_lock("file", str(lock_path.resolve())):
                yield
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def publish_once(staged: Path, target: Path) -> None:
    """Install a private staging file without overwriting an existing entry.

    Native filesystems publish a hard link. Emscripten's worker-private
    filesystem lacks hard links. Reserve the destination exclusively and
    replace the reservation in the same synchronous worker turn. Callers
    must tolerate the staging file having been consumed.
    """
    if sys.platform != "emscripten":
        os.link(staged, target)
        return
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.close(fd)
        os.replace(staged, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
