"""A module's or a signature's name names nothing else in its scope.

A token that reads a module's name reads the module, so another
declaration of the same name in one region (a record, a family, a
computation) could never be reached. Such a declaration is refused with
``module-alias-clash``, which names both declarations. At v0.97.0 both
were accepted, and the other declaration's first use as a type was
refused with an internal module identifier; a released file could
declare it and never use it. No rename can be chosen for the author,
since either name may be the one other modules import, so the hop finds
the clash in the compiler's own table of the file's declarations (their
names, kinds, regions and statements, read from the migrated text alone,
without resolving imports) and refuses it, naming both declarations and
asking for one to be renamed. A file the compiler refuses before it reads
its declarations (an ``import`` inside a module body, say) cannot be
checked, and is noted with the compiler's diagnostic. A scan of the
repository corpus found no such name.
"""

from __future__ import annotations

from quivers.cli.migrations._common import MigrationError, SchemaView
from quivers.cli.migrations._features import Edit, Feature
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.parser import ParseError
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.parser.scopes import Declared

__all__: list[str] = []

_MODULE_KINDS = frozenset({"module", "signature"})


def _phrase(kind: str) -> str:
    words = kind.replace("_", " ")
    return f"{'an' if words[0] in 'aeiou' else 'a'} {words}"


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

    The file is read after the syntactic rewrites, in the target surface
    the compiler reads.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.
    context : FileContext
        The file's place in the unit; only its own text is read, and a file
        whose declarations the compiler cannot read is noted.

    Returns
    -------
    list[Edit]
        Nothing: a clash is refused, and a file without one is unchanged.

    Raises
    ------
    MigrationError
        If one statement of a region declares a name as a module or a
        signature and another statement of that region declares it too,
        naming both.
    """
    text = view.source.decode("utf-8")
    if "module" not in text and "signature" not in text:
        return []
    try:
        names = file_names(parse_tree(text, context.path), context.path)
    except ParseError as error:
        context.note(
            1,
            1,
            "the compiler refuses this file before it reads its declarations, so "
            "the hop could not check that no module or signature shares its name "
            f"with another declaration: {error}",
        )
        return []
    by_name: dict[str, list[Declared]] = {}
    for item in (*names.declarations, *names.nested_declarations):
        by_name.setdefault(item.name, []).append(item)
    for declared in by_name.values():
        ordered = sorted(declared, key=lambda item: item.start)
        for index, later in enumerate(ordered):
            for earlier in ordered[:index]:
                if (
                    earlier.region != later.region
                    or earlier.statement == later.statement
                ):
                    continue
                kinds = {earlier.kind, later.kind}
                if not kinds & _MODULE_KINDS:
                    continue
                owner = "module" if "module" in kinds else "signature"
                raise MigrationError(
                    f"line {later.line}, column {later.column}: {later.name!r} names "
                    f"both {_phrase(earlier.kind)}, declared at line {earlier.line}, "
                    f"and {_phrase(later.kind)}; the name of a {owner} names nothing "
                    "else in its scope; rename one of the two declarations and every "
                    "use of it instead"
                )
    return []


FEATURE = Feature(
    name="module_name_clashes",
    unit_collectors=(shared_names,),
    site_bound=site_bound,
)
