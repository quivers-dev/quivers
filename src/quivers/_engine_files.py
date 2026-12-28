"""Whether the files a process runs on are still those its identity describes.

[`engine_identity`][quivers.incremental.engine.engine_identity] is read from
the files on disk, while the code that runs was imported from them at various
times. If a file is edited while a process runs, the process may compute a
result with the old code, or with old and new modules together, and keep it
under an identity that describes only one of them. A later process with that
identity would read a result its own code does not give.

`store_usable` prevents this. Each file the identity is computed from is
recorded with its size and times (`watch_engine_file`), and every access to a store
compares all of them again. A process is *stale* from the moment a file is
found that changed after `quivers` was imported, or that has no known content.
A stale process neither reads nor writes entries that depend on the engine, for
the rest of its life: it computes each result again. Such an access is counted
(`skipped_accesses`) and logged at debug level, and is never an error.

The comparison costs one ``stat`` for each file, some 1,600 of them, which
takes 3 to 13 ms. A read compares only when it finds an entry.

The guard has four limits. An edit that is undone within the resolution of the
file system's times, and leaves the size as it was, is not seen. A file added to
the package while the process runs is not seen unless an existing file changes
to use it. A dependency that was imported before `quivers`, and edited before
`quivers` was imported, is taken to be what is on disk. Python's own bytecode
cache trusts a source file's size and modification time, so a module edited
with both restored may run as it was.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from pathlib import Path

from quivers._started import STARTED_NS

_LOGGER = logging.getLogger(__name__)

_CLOCK_MARGIN_NS = 2 * 10**9
"""How far a file system's times may lag the clock that `STARTED_NS` reads. The
coarsest times in use are whole or even seconds."""


class EngineFiles:
    """The files an engine identity was computed from, as they were then.

    Parameters
    ----------
    started_ns : int
        When the process began to import `quivers`, in nanoseconds since the
        epoch.
    """

    def __init__(self, started_ns: int) -> None:
        self.started_ns = started_ns
        self.seen: dict[str, tuple[int, int, int]] = {}
        self.stale: str | None = None
        self.skipped: Counter[str] = Counter()

    def watch(self, path: Path, status: os.stat_result) -> None:
        """Record a file the identity is computed from.

        Parameters
        ----------
        path : Path
            The file.
        status : os.stat_result
            Its status, taken before its content was read. The first status
            recorded for a file is the one compared.
        """
        state = (status.st_size, status.st_mtime_ns, status.st_ctime_ns)
        self.seen.setdefault(str(path), state)
        if max(state[1:]) > self.started_ns - _CLOCK_MARGIN_NS:
            self.mark_stale(f"{path} changed after the process started")

    def mark_stale(self, reason: str) -> None:
        """Stop the process from using entries that depend on the engine.

        Parameters
        ----------
        reason : str
            Why the identity does not describe the code that runs. The first
            reason is kept.
        """
        if self.stale is None:
            self.stale = reason

    def usable(self, access: str) -> bool:
        """Whether this process may read or write an entry.

        Parameters
        ----------
        access : str
            What is accessed, for the count and the log.

        Returns
        -------
        bool
            Whether every recorded file is as it was. The access is counted
            as skipped when it is not.
        """
        if self.stale is None:
            for path, state in self.seen.items():
                try:
                    status = os.stat(path)
                except OSError:
                    self.mark_stale(f"{path} was removed")
                    break
                if (status.st_size, status.st_mtime_ns, status.st_ctime_ns) != state:
                    self.mark_stale(f"{path} changed")
                    break
        if self.stale is None:
            return True
        self.skipped[access] += 1
        _LOGGER.debug("store access skipped (%s): %s", access, self.stale)
        return False


ENGINE_FILES = EngineFiles(STARTED_NS)
"""The files of this process's engine."""


def watch_engine_file(path: Path, status: os.stat_result) -> None:
    """Record a file that this process's engine identity is computed from.

    Parameters
    ----------
    path : Path
        The file.
    status : os.stat_result
        Its status, taken before its content was read.
    """
    ENGINE_FILES.watch(path, status)


def distrust_engine(reason: str) -> None:
    """Stop this process from using entries that depend on the engine.

    Parameters
    ----------
    reason : str
        Why the identity does not describe the code that runs.
    """
    ENGINE_FILES.mark_stale(reason)


def store_usable(access: str) -> bool:
    """Whether this process may read or write an entry that depends on the engine.

    Parameters
    ----------
    access : str
        What is accessed, for the count and the log.

    Returns
    -------
    bool
        Whether the engine's files are as they were when its identity was
        computed.
    """
    return ENGINE_FILES.usable(access)


def skipped_accesses() -> dict[str, int]:
    """How many accesses this process skipped, by what was accessed.

    Returns
    -------
    dict[str, int]
        The counts; empty for a process that is not stale.
    """
    return dict(ENGINE_FILES.skipped)


__all__ = [
    "ENGINE_FILES",
    "EngineFiles",
    "distrust_engine",
    "skipped_accesses",
    "store_usable",
    "watch_engine_file",
]
