"""A declaration may not take a name the meta library newly declares.

The meta library now describes the rules of a deduction as data, so it
declares the families ``RuleSet``, ``RuleDesc``, ``RuleTerm``,
``RuleCondition``, ``RuleWeight``, ``LawDesc``, ``OperationDesc`` and
``RuleVerdict`` with their constructors. A module with a meta phase, its own
or that of a module it imports, has the library in scope, and its meta
declarations, families and index sorts may not reuse one of the library's
names: the compiler refuses one with ``qiec-meta-name``. At v0.97.0 these
names were free.

A family is part of its module's interface, which files outside the unit may
import, so no rename can be chosen for the author. The hop asks the compiler
which declarations of the interpreted module clash
(`quivers.dsl.meta.phase.library_name_clashes`) and refuses the file at the
first, with the name and the rename to make. A file without a meta phase
keeps its declarations, and so does one whose clashing name is a run-time
computation or lies in a module body.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.meta.library import meta_library
from quivers.dsl.meta.phase import library_name_clashes
from quivers.dsl.modules.interpret import interpret

__all__: list[str] = []


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file: none, since it refuses.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Zero.
    """
    del view
    return 0


def _declares_library_name(view: SchemaView) -> bool:
    """Whether some declaration of the file is named like the library's."""
    names = meta_library().names
    return any(
        (name := view.field(vertex.id, "name")) is not None and view.text(name) in names
        for vertex in view.schema.vertices
    )


def reused_names(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a file whose declaration takes a name of the meta library.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The file's place in the unit, through which its imports are read.

    Returns
    -------
    list[Edit]
        Nothing: a clash is refused, and a file without one is unchanged.

    Raises
    ------
    MigrationError
        If a declaration of a file with a meta phase reuses a library name,
        at the declaration, or if such a file's imports do not resolve.
    """
    if not _declares_library_name(view):
        return []
    module = interpret(context.unit.graph(context.path)).module
    for declaration, name in library_name_clashes(module):
        raise MigrationError(
            f"line {declaration.line}, column {declaration.col + 1}: "
            f"{declaration.name!r} declares {name!r}, which the meta library "
            "declares, and the library is in scope in every module with a meta "
            f"phase; rename {name!r} and every use of it instead"
        )
    return []


_FAMILY = b"family RuleSet : Type\n    constructor Rules : Int -> RuleSet\n"
_DERIVING = b"\nfamily Color : Type deriving (Fold)\n    constructor Red : Color\n"

FEATURE = Feature(
    name="meta_library_names",
    unit_collectors=(reused_names,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(name="no-meta-phase", source=_FAMILY),
        IdentityProbe(
            name="run-time-computation",
            source=b"define RulesHold(x : Int) : Int !{} =\n    return x\n" + _DERIVING,
        ),
    ),
    cuts=(
        Cut(
            name="family",
            source=_FAMILY + _DERIVING,
            line=1,
            column=1,
            replacement="rename 'RuleSet' and every use of it",
        ),
        Cut(
            name="constructor",
            source=b"family Outcome2 : Type\n    constructor RulesHold : Outcome2\n"
            + _DERIVING,
            line=1,
            column=1,
            replacement="rename 'RulesHold' and every use of it",
        ),
        Cut(
            name="meta-declaration",
            source=b"meta define RuleFails(n : Int) : Int !{} =\n    return n\n",
            line=1,
            column=6,
            replacement="rename 'RuleFails' and every use of it",
        ),
    ),
)
