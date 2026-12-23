"""A certificate's lexical leaf belongs to a deduction with a lexicon.

The grammar is unchanged. A deduction's ``Certificate`` family has one leaf
constructor per kind of axiom it has: ``Certificate.fact`` for a fact
given to a query, and ``Certificate.lexical`` for a lexicon entry at a
token position. At v0.96.0 every deduction declared both, so a deduction
with no lexicon declared a lexical leaf that no certificate of it could
contain. The working compiler declares ``Certificate.lexical`` only for a
deduction with a lexicon, so a released file naming it for a deduction
without one no longer checks.

No construct changes meaning: the leaf either exists, with its released
fields, or is not declared and the reference is refused when checked. The
hop refuses the reference where the file itself shows that the deduction
has no lexicon: a deduction declared in the file with no inline lexicon,
no lexicon file and no lexicon modules, which extends and refines nothing
a lexicon could come from. A deduction declared elsewhere, or one whose
lexicon may come from what it extends, is left to the checker, whose
diagnostic names the missing member. A search of the repository corpus
and of the package workspaces found no reference to ``Certificate.lexical``
outside lexical deductions.
"""

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names

_LEAF = ".Certificate.lexical"
"""The member path a lexical leaf is named by, after its deduction."""

_LEXICON_SOURCES = frozenset(
    {
        "deduction_lexicon",
        "deduction_lexicon_from_file",
        "deduction_lexicon_modules",
        "deduction_extends",
        "deduction_refines",
    }
)
"""The clauses of a deduction a lexicon can come from."""

_REPLACEMENT = (
    "a fact leaf (`Certificate.fact`), or give the deduction a lexicon whose "
    "entries the certificate records"
)


def _lexicon_free(view: SchemaView) -> dict[str, int]:
    """The deductions the file declares that cannot have a lexicon.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    dict[str, int]
        Each such deduction's name and the offset of its declaration.
    """
    found: dict[str, int] = {}
    for vid in view.top_level_decls():
        if view.kind(vid) != "deduction_decl":
            continue
        name = view.field(vid, "name")
        if name is None:
            continue
        if any(
            view.kind(child) in _LEXICON_SOURCES for child in view.outgoing_vids(vid)
        ):
            continue
        found[view.text(name)] = view.span(vid)[0]
    return found


def _refuse_lexical_leaves(view: SchemaView) -> tuple[Edit, ...]:
    """Refuse a lexical leaf of a deduction that has no lexicon.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    tuple[Edit, ...]
        An empty tuple when every lexical leaf named belongs to a deduction
        that may have a lexicon.

    Raises
    ------
    MigrationError
        At the first reference to the lexical leaf of a deduction the file
        declares without any source of a lexicon.
    """
    free = _lexicon_free(view)
    if not free:
        return ()
    names = analyze_names(ParseTree(view.schema, view.source))
    for use in sorted((*names.occurrences, *names.nested), key=lambda item: item.start):
        if use.local or use.role != "reference" or not use.text.endswith(_LEAF):
            continue
        deduction = use.text[: -len(_LEAF)]
        if deduction not in free:
            continue
        raise refusal(
            view,
            use.start,
            f"deduction {deduction!r} has no lexicon, so its certificates have "
            "no lexical leaf",
            _REPLACEMENT,
        )
    return ()


_NONLEXICAL = b"""import std.semiring

object Word : FinSet 1

deduction G[W = std.semiring.Boolean] : Word -> Word [start=done]
    atoms need, done
    rule r : need |- done
"""

FEATURE = Feature(
    name="certificate_leaves",
    file_collectors=(_refuse_lexical_leaves,),
    probes=(
        IdentityProbe(
            name="fact-leaf-of-a-nonlexical-deduction",
            source=_NONLEXICAL
            + b"""
define leaf() : G.Certificate !{} =
    G.Certificate.fact(G.need, 0)
""",
        ),
        IdentityProbe(
            name="lexical-leaf-of-a-lexical-deduction",
            source=b"""import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, S, accepted, word
    rule finish : span(I, J, S) |- accepted(I, J)
    lexicon
        "word" : S = word

define leaf() : G.Certificate !{} =
    G.Certificate.lexical(G.span(0, 1, G.S, G.word), 0, 0)
""",
        ),
    ),
    cuts=(
        Cut(
            name="lexical-leaf-called",
            source=_NONLEXICAL
            + b"""
define leaf() : G.Certificate !{} =
    G.Certificate.lexical(G.need, 0, 0)
""",
            line=10,
            column=5,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="lexical-leaf-as-a-value",
            source=_NONLEXICAL
            + b"""
define leaf() : G.Certificate !{} =
    let make = G.Certificate.lexical
    make(G.need, 0, 0)
""",
            line=10,
            column=16,
            replacement=_REPLACEMENT,
        ),
    ),
)

__all__: list[str] = []
