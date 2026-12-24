"""A module's or a signature's name names nothing else in its scope.

A token that reads a module's name reads the module, so another
declaration of the same name in one region (a record, a family, a
computation) could never be reached. Such a declaration is refused with
``module-alias-clash``, which names both declarations. At v0.97.0 both
were accepted, and the other declaration's first use as a type was
refused with an internal module identifier; a released file could
declare it and never use it. No rename can be chosen for the author,
since either name may be the one other modules import, so the hop finds
the clash by resolving the unit and refuses it, naming both declarations
and asking for one to be renamed. A scan of the repository corpus found
no such name.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, Feature
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.modules.errors import ModuleError

__all__: list[str] = []

_MODULE_KINDS = frozenset({"module_decl", "signature_decl"})
_CLASH = "module-alias-clash"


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


def shared_names(view: SchemaView, context: FileContext) -> list[Edit]:
    """Refuse a file that declares a module's name for another declaration.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The unit, which resolves the file's names.

    Returns
    -------
    list[Edit]
        Nothing: a clash is refused, and a file without one is unchanged.

    Raises
    ------
    MigrationError
        If the file declares a module or a signature whose name another
        declaration of its region shares, naming both; or if the file does
        not resolve for another reason.
    """
    if not any(
        view.kind(vertex.id) in _MODULE_KINDS for vertex in view.schema.vertices
    ):
        return []
    try:
        context.unit.graph(context.path)
    except MigrationError as error:
        cause = error.__cause__
        if isinstance(cause, ModuleError) and cause.code == _CLASH:
            location = cause.diagnostic.location
            raise MigrationError(
                f"line {location.line}, column {location.column}: "
                f"{cause.diagnostic.message}; rename one of the two declarations "
                "and every use of it instead"
            ) from error
        raise
    return []


FEATURE = Feature(
    name="module_name_clashes",
    unit_collectors=(shared_names,),
    site_bound=site_bound,
)
