"""The meta-phase library: the prelude and the built-in deriving handlers.

Both are ordinary QVR source shipped with quivers. Their declarations are in
scope in the meta phase of every module, so a module's own declarations may
not reuse their names there.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import Module, Statement
from quivers.dsl.ast_nodes.qiec import (
    QiecComputationDecl,
    QiecEffectInstanceDecl,
    QiecFamilyDecl,
    QiecHandlerDecl,
    QiecIndexDecl,
    QiecPatternSynonymDecl,
)
from quivers.dsl.parser import parse
from quivers.dsl.source_files import observe_source
from quivers.qiec.content_hash import CoreJson, tagged_digest

LIBRARY_DIRECTORY = Path(__file__).resolve().parent
"""The directory the library's source files live in."""

LIBRARY_FILES: tuple[str, ...] = (
    "prelude.qvr",
    "rules.qvr",
    "deriving.qvr",
    "ornaments.qvr",
)
"""The library sources, in the order their declarations enter the meta phase."""


class MetaLibrary(ValueModel):
    """The parsed meta-phase library.

    Parameters
    ----------
    statements
        Every library declaration, in file order.
    names
        Every name the library declares in any namespace: families,
        constructors, computations, effect instances, and handlers.
    computations
        The names of the library's computations.
    deriving
        The library's families with a deriving clause. `statements` holds
        them without it; the meta phase generates an instance the clause
        names when a module's meta code calls it.
    digest
        The content-hash-domain digest, of kind ``meta-library``, of the
        library's source files, which enters the provenance of every
        declaration the meta phase generates.
    """

    statements: tuple[Statement, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    names: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    computations: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    deriving: tuple[QiecFamilyDecl, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    digest: str


def declared_names(statement: Statement) -> tuple[str, ...]:
    """The names a declaration introduces in any namespace.

    Parameters
    ----------
    statement : Statement
        The declaration.

    Returns
    -------
    tuple[str, ...]
        A family's name and its constructors' names, an index sort's name and
        its constructors' names, or the name of a computation, effect
        instance, handler, or pattern synonym. Other statements contribute
        no names.
    """
    if isinstance(statement, QiecFamilyDecl):
        return (statement.name, *(c.name for c in statement.constructors))
    if isinstance(statement, QiecIndexDecl):
        return (statement.name, *(c.name for c in statement.constructors))
    if isinstance(
        statement,
        QiecComputationDecl
        | QiecEffectInstanceDecl
        | QiecHandlerDecl
        | QiecPatternSynonymDecl,
    ):
        return (statement.name,)
    return ()


@cache
def _disk_sources() -> tuple[bytes, ...]:
    """The library's files as shipped, read once per process."""
    return tuple((LIBRARY_DIRECTORY / name).read_bytes() for name in LIBRARY_FILES)


def meta_library() -> MetaLibrary:
    """The parsed meta-phase library.

    Each library file is read through `quivers.dsl.source_files`, so a
    scope that stands in for one gives its bytes and a recording scope
    notes the read; the shipped files are read once per process, and the
    library is parsed once per distinct set of sources.

    Returns
    -------
    MetaLibrary
        The library's declarations, names, and digest.
    """
    shipped = _disk_sources()
    sources = tuple(
        found
        if (found := observe_source(LIBRARY_DIRECTORY / name)) is not None
        else disk
        for name, disk in zip(LIBRARY_FILES, shipped, strict=True)
    )
    return _parsed_library(sources)


@cache
def _parsed_library(files: tuple[bytes, ...]) -> MetaLibrary:
    """Parse the library from its files' bytes, in `LIBRARY_FILES` order."""
    statements: list[Statement] = []
    sources: dict[str, CoreJson] = {}
    for name, source in zip(LIBRARY_FILES, files, strict=True):
        path = LIBRARY_DIRECTORY / name
        sources[name] = source.decode("utf-8")
        module: Module = parse(source, file_path=str(path))
        statements.extend(module.statements)
    names = frozenset(
        name for statement in statements for name in declared_names(statement)
    )
    computations = frozenset(
        statement.name
        for statement in statements
        if isinstance(statement, QiecComputationDecl)
    )
    return MetaLibrary(
        statements=tuple(
            statement.with_(deriving=())
            if isinstance(statement, QiecFamilyDecl)
            else statement
            for statement in statements
        ),
        names=names,
        computations=computations,
        deriving=tuple(
            statement
            for statement in statements
            if isinstance(statement, QiecFamilyDecl) and statement.deriving
        ),
        digest=tagged_digest("meta-library", sources),
    )


__all__ = [
    "LIBRARY_DIRECTORY",
    "LIBRARY_FILES",
    "MetaLibrary",
    "declared_names",
    "meta_library",
]
