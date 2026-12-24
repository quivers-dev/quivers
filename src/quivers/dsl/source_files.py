"""Read QVR source files through a scope that may stand in for them.

Every module the compiler loads from disk, and every file of the meta-phase
library, is read here. A scope may give some files other bytes
(`source_overrides`): within it a read of such a file returns those bytes,
as if they were on disk. A scope may also record which files are read
(`recorded_source_reads`). A migration run uses both: once a unit has
migrated, the units that import it are checked against its migrated text,
and the files a unit's module graphs load tell the run which units it must
migrate first, before it checks any of them (`sources_loaded`).

Both scopes are context variables, so each is visible to the code running
inside it and to nothing else.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MappingProxyType

_EMPTY: Mapping[Path, bytes] = MappingProxyType({})

_OVERRIDES: ContextVar[Mapping[Path, bytes]] = ContextVar(
    "quivers_source_overrides", default=_EMPTY
)
"""The bytes that stand in for files, by resolved path."""

_READS: ContextVar[set[Path] | None] = ContextVar("quivers_source_reads", default=None)
"""The resolved paths read in the innermost recording scope, if any."""

_LOADED: ContextVar[Callable[[], None] | None] = ContextVar(
    "quivers_sources_loaded", default=None
)
"""What the innermost recording scope does once a module graph is loaded."""


def observe_source(path: str | Path) -> bytes | None:
    """Note a read of a source file and give the bytes standing in for it.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    bytes | None
        The bytes the enclosing `source_overrides` scope gives the file,
        or None when it gives none and the file is read from disk.
    """
    resolved = Path(path).resolve()
    reads = _READS.get()
    if reads is not None:
        reads.add(resolved)
    return _OVERRIDES.get().get(resolved)


def read_source_text(path: str | Path) -> str:
    """The text of a source file, as the enclosing scope gives it.

    Parameters
    ----------
    path : str | Path
        The file.

    Returns
    -------
    str
        The file's UTF-8 text with universal newlines, as
        ``Path.read_text`` reads it; the standing-in bytes are decoded the
        same way.

    Raises
    ------
    OSError
        If the file is read from disk and cannot be.
    UnicodeDecodeError
        If the bytes are not UTF-8.
    """
    found = observe_source(path)
    if found is None:
        return Path(path).read_text(encoding="utf-8")
    with io.TextIOWrapper(io.BytesIO(found), encoding="utf-8") as stream:
        return stream.read()


@contextmanager
def source_overrides(files: Mapping[Path, bytes]) -> Iterator[None]:
    """Read some files as other bytes within the scope.

    Parameters
    ----------
    files : Mapping[Path, bytes]
        The bytes each file reads as. They replace whatever an enclosing
        scope gives the same file, and add to what it gives others.

    Yields
    ------
    None
        Control, with the files read as given.
    """
    combined = dict(_OVERRIDES.get())
    combined.update((Path(path).resolve(), data) for path, data in files.items())
    token = _OVERRIDES.set(MappingProxyType(combined))
    try:
        yield
    finally:
        _OVERRIDES.reset(token)


def sources_loaded() -> None:
    """Tell the enclosing recording scope that a module graph is loaded.

    Every file of the graph has been read, and nothing of it is checked
    yet, so a scope that will not use a check of the graph as it stands
    can end here. Outside a recording scope given a ``loaded`` this does
    nothing; an exception ``loaded`` raises propagates.
    """
    loaded = _LOADED.get()
    if loaded is not None:
        loaded()


@contextmanager
def recorded_source_reads(
    loaded: Callable[[set[Path]], None] | None = None,
) -> Iterator[set[Path]]:
    """Record the source files read within the scope.

    Parameters
    ----------
    loaded : Callable[[set[Path]], None] | None
        Called with the paths recorded so far each time a module graph the
        scope will check is loaded (`sources_loaded`). It ends the scope
        by raising.

    Yields
    ------
    set[Path]
        The resolved path of every file read in the scope, filled as the
        scope runs. A nested recording scope records its own reads, and
        they are added to this set when it ends.
    """
    reads: set[Path] = set()
    outer = _READS.get()
    token = _READS.set(reads)
    loaded_token = _LOADED.set(None if loaded is None else lambda: loaded(reads))
    try:
        yield reads
    finally:
        _LOADED.reset(loaded_token)
        _READS.reset(token)
        if outer is not None:
            outer.update(reads)


__all__ = [
    "observe_source",
    "read_source_text",
    "recorded_source_reads",
    "source_overrides",
    "sources_loaded",
]
