"""Where a compiler's checked lowering of a program comes from.

Lowering a program to its checked QIEC module (`_lower_qvr_with_companions`)
is the dominant cost of checking a program that declares deductions, and it
is a function of the program's text, the names it is lowered under, the
tables its relations read, and the compiler. A `CheckedLowerings` provider
is consulted with a key of the first three (`lowering_key`); one that keeps
lowerings, such as the project cache a command runs in, adds the compiler's
identity, so two lowerings of one program, in one process or in two, are
made once. Outside such a block every lowering is made afresh.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Protocol

from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.qiec import QiecRelationDecl
from quivers.dsl.qiec_lowering import CheckedQvrQiec
from quivers.qiec.content_hash import CoreJson, content_digest, tagged_digest

LOWERING_TAG = "checked-lowering"
"""The domain tag of a lowering key."""


class CheckedLowerings(Protocol):
    """Where the checked lowering of a program comes from."""

    def lowered(self, key: str, lower: Callable[[], CheckedQvrQiec]) -> CheckedQvrQiec:
        """The lowering a key names, made by ``lower`` when none is kept.

        Parameters
        ----------
        key : str
            The program's lowering key (`lowering_key`).
        lower : Callable[[], CheckedQvrQiec]
            Makes the lowering; its exceptions propagate.

        Returns
        -------
        CheckedQvrQiec
            The lowering.
        """
        ...


class DirectLowerings:
    """Every lowering made afresh, as a program outside a command makes it."""

    def lowered(self, key: str, lower: Callable[[], CheckedQvrQiec]) -> CheckedQvrQiec:
        """Make the lowering.

        Parameters
        ----------
        key : str
            The program's lowering key, unread.
        lower : Callable[[], CheckedQvrQiec]
            Makes the lowering.

        Returns
        -------
        CheckedQvrQiec
            The lowering ``lower`` makes.
        """
        return lower()


_CHECKED_LOWERINGS: ContextVar[CheckedLowerings] = ContextVar(
    "checked_lowerings", default=DirectLowerings()
)


def checked_lowerings() -> CheckedLowerings:
    """The provider of checked lowerings in the current context.

    Returns
    -------
    CheckedLowerings
        The provider a command installed, or `DirectLowerings`.
    """
    return _CHECKED_LOWERINGS.get()


@contextmanager
def using_checked_lowerings(lowerings: CheckedLowerings) -> Iterator[None]:
    """Read checked lowerings from ``lowerings`` within the block.

    Parameters
    ----------
    lowerings : CheckedLowerings
        The provider.

    Yields
    ------
    None
        Control, with ``lowerings`` installed.
    """
    token = _CHECKED_LOWERINGS.set(lowerings)
    try:
        yield
    finally:
        _CHECKED_LOWERINGS.reset(token)


def _file_digest(path: Path) -> str | None:
    """The digest of a file's bytes, or None when it cannot be read.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str or None
        Its BLAKE3 digest.
    """
    try:
        return content_digest(path.read_bytes())
    except OSError:
        return None


def lowering_key(
    module: Module,
    *,
    module_name: str | None,
    file_path: str,
    members: Iterable[str],
    elaborate_programs: bool,
) -> str:
    """The key of a program's checked lowering, without the compiler's identity.

    Parameters
    ----------
    module : Module
        The flat program lowered; every module it imports is in it.
    module_name : str or None
        The name its identities derive from.
    file_path : str
        The root file, which diagnostics name and relative table paths are
        read against.
    members : Iterable[str]
        The generated members declared although the program does not write
        them.
    elaborate_programs : bool
        Whether ``program`` declarations become computations.

    Returns
    -------
    str
        The digest of the program's text, the names, the members, and the
        bytes of every relation table it reads.
    """
    tables: dict[str, CoreJson] = {}
    for statement in module.statements:
        source = statement.source if isinstance(statement, QiecRelationDecl) else None
        if isinstance(source, str):
            table = Path(source)
            if not table.is_absolute():
                table = Path(file_path).parent / table
            tables[str(table)] = _file_digest(table)
    form: dict[str, CoreJson] = {
        "program": content_digest(module.model_dump_json().encode("utf-8")),
        "module_name": module_name,
        "file_path": file_path,
        "members": list[CoreJson](sorted(members)),
        "elaborate_programs": elaborate_programs,
        "tables": tables,
    }
    return tagged_digest(LOWERING_TAG, form)


__all__ = [
    "CheckedLowerings",
    "DirectLowerings",
    "checked_lowerings",
    "lowering_key",
    "using_checked_lowerings",
]
