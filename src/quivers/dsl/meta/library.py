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
from quivers.qiec.content_hash import CoreJson, tagged_digest

LIBRARY_DIRECTORY = Path(__file__).resolve().parent
"""The directory the library's source files live in."""

LIBRARY_FILES: tuple[str, ...] = ("prelude.qvr", "deriving.qvr", "ornaments.qvr")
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
    digest
        The content-hash-domain digest, of kind ``meta-library``, of the
        library's source files, which enters the provenance of every
        declaration the meta phase generates.
    """

    statements: tuple[Statement, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    names: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    computations: frozenset[str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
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
def meta_library() -> MetaLibrary:
    """Parse the meta-phase library once per process.

    Returns
    -------
    MetaLibrary
        The library's declarations, names, and digest.
    """
    statements: list[Statement] = []
    sources: dict[str, CoreJson] = {}
    for name in LIBRARY_FILES:
        path = LIBRARY_DIRECTORY / name
        source = path.read_bytes()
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
        statements=tuple(statements),
        names=names,
        computations=computations,
        digest=tagged_digest("meta-library", sources),
    )


__all__ = [
    "LIBRARY_DIRECTORY",
    "LIBRARY_FILES",
    "MetaLibrary",
    "declared_names",
    "meta_library",
]
