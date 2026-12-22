"""A dotted pattern head through an import names the imported declaration.

The grammar is unchanged. A deduction's patterns are its own language of
labels, and at v0.96.0 every token in them was a label, dotted or not, so
``need(P.Conj(A, B))`` applied an implicit item constructor spelled
``P.Conj``. The working compiler reads a dotted head or atom of a pattern
whose first segment names an import of the file as a reference through that
import, as every other position does, so the same text applies the
constructor ``Conj`` of the module imported as ``P``.

That changes the meaning of a released file that spells such a label, and no
rewrite keeps it: an undotted spelling changes the generated member names
of the item constructor. The hop therefore refuses the label at its
position. A dotted label whose first segment names no import, such as the
variable constructor ``Term.var`` of a syntax sort, keeps its meaning and its
bytes. A search of the repository corpus, its fenced documentation blocks
and test sources, and the package workspaces found no dotted pattern head
through an import.

The same reading reaches the heads and arguments of a view's templates and
of the equations a view sends, ``fork(x, y) => node(C.Named("k"), x, y)``.
That is an extension: at v0.96.0 such a label named no atom and no
constructor of the view's module, and the deduction composing the view was
refused, so no released file that compiles spells one, and the hop leaves
those positions alone.

A bare pattern label that one ``open`` or selection list resolves to an
imported constructor, such as ``Plain`` under ``open C (Plain)``, is that
constructor in the working compiler, after the deduction's own atoms,
binders and item constructors. At v0.96.0 the same label was a pattern
variable when nullary and was refused as no atom when applied, so only a
nullary one changes meaning. Whether a label is such a constructor depends
on the imported module's interface, which a hop does not read. A search of
the repository corpus, its fenced documentation blocks and the package
workspaces found every file that opens an import and states a deduction or
a view; in each, the bare labels that an open reaches are atoms the
deduction declares, which keep their meaning, and the remaining bare
labels are single-letter variables no opened module declares as
constructors. The hop leaves those positions alone.
"""

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names

_PATTERN_HEADS = frozenset(
    {("object_effect_apply", "effect"), ("object_atom", "<child>")}
)
"""The label positions of a pattern: an applied head and an atom."""

_REPLACEMENT = (
    "a label without a dot for an item constructor of the deduction, or the "
    "imported declaration the path names"
)


def _refuse_qualified_heads(view: SchemaView) -> tuple[Edit, ...]:
    """Refuse a dotted pattern label whose first segment names an import.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    tuple[Edit, ...]
        An empty tuple when no pattern label is a path through an import.

    Raises
    ------
    MigrationError
        At the first pattern label that is such a path.
    """
    names = analyze_names(ParseTree(view.schema, view.source))
    prefixes = {
        record.alias if record.alias else record.path for record in names.imports
    }
    if not prefixes:
        return ()
    declared = {item.name for item in names.declarations}
    for use in sorted((*names.occurrences, *names.nested), key=lambda item: item.start):
        if (
            use.role != "label"
            or use.local
            or (use.parent_kind, use.field) not in _PATTERN_HEADS
        ):
            continue
        prefix = next(
            (
                prefix
                for prefix in prefixes
                if use.text.startswith(prefix + ".")
                and prefix.split(".")[0] not in declared
            ),
            None,
        )
        if prefix is None:
            continue
        raise refusal(
            view,
            use.start,
            f"the pattern label {use.text!r} is a path through the import "
            f"{prefix!r}, and names the imported declaration",
            _REPLACEMENT,
        )
    return ()


_DEDUCTION = b"""import std.semiring
import logic as P

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
"""

FEATURE = Feature(
    name="qualified_pattern_heads",
    file_collectors=(_refuse_qualified_heads,),
    probes=(
        IdentityProbe(
            name="undotted-and-syntax-member-labels",
            source=_DEDUCTION
            + b"""    rule r : need(pair(A, Term.var(i))) |- done
""",
        ),
    ),
    cuts=(
        Cut(
            name="applied-head-through-an-alias",
            source=_DEDUCTION
            + b"""    rule r : need(P.Conj(A, B)) |- done
""",
            line=8,
            column=19,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="atom-through-an-alias",
            source=_DEDUCTION
            + b"""    rule r : need(P.Top) |- done
""",
            line=8,
            column=19,
            replacement=_REPLACEMENT,
        ),
    ),
)

__all__: list[str] = []
