"""A deduction's symbols may not be named as the values it provides.

The grammar is unchanged. Below a deduction ``D`` a program names the
values every deduction provides, ``D.run``, ``D.show``, ``D.goals``,
``D.closure``, the fact-list cells ``D.weighted_nil`` and
``D.weighted_cons``, the chart cells ``D.chart_nil`` and ``D.chart_cons``,
and the ends and entries of the outcome, proof and Boolean outcome rows.
An atom, binder or item constructor is a value below the deduction too, so
the working compiler refuses one named as a provided value where it is
declared or applied. At v0.96.0 such a symbol was accepted and replaced the
member it shared a name with, or failed inside the kernel.

No rewrite keeps the file's meaning: renaming the symbol renames the item
constructor ``D.<symbol>`` that other modules may name, and keeping it
leaves the provided member unreachable. The hop refuses the symbol at its
first declaration or application in a deduction or deduction signature the
file declares, with the rename to make. A symbol named as a provided family
or handler, such as ``W`` or ``Certificate``, stands beside the family and
keeps its meaning; the ``deduction_bounds`` feature records that case. A
search of the repository corpus, its fenced documentation blocks and test
sources, and the package workspaces found no symbol named as a provided
value.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal
from quivers.cli.migrations.v0_96_0_to_v0_97_0._deductions import (
    RESERVED_MEMBERS,
    subtree,
)

__all__: list[str] = []

_DECLARATIONS = frozenset({"deduction_decl", "deduction_signature_decl"})
"""The declarations whose symbols are values below a deduction."""

_SYMBOL_POSITIONS = frozenset(
    {
        ("deduction_atoms", "atoms"),
        ("atom_features", "name"),
        ("deduction_item_constructor", "name"),
        ("deduction_binders", "binders"),
        ("object_effect_apply", "effect"),
    }
)
"""Where a symbol is declared, or applied without a declaration."""

_REPLACEMENT = (
    "another name for the symbol, changed wherever this file and the "
    "modules importing it use it"
)


def _refuse_reserved_symbols(view: SchemaView) -> tuple[Edit, ...]:
    """Refuse a symbol named as a value every deduction provides.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    tuple[Edit, ...]
        An empty tuple when no symbol takes such a name.

    Raises
    ------
    MigrationError
        At the first declaration or application of such a symbol.
    """
    for vid in view.top_level_decls():
        if view.kind(vid) not in _DECLARATIONS:
            continue
        name = view.field(vid, "name")
        owner = view.text(name) if name is not None else "the deduction"
        for parent, edge, child in subtree(view, vid):
            if (view.kind(parent), edge) not in _SYMBOL_POSITIONS:
                continue
            if view.kind(child) != "identifier":
                continue
            symbol = view.text(child)
            description = RESERVED_MEMBERS.get(symbol)
            if description is None:
                continue
            raise refusal(
                view,
                view.span(child)[0],
                f"{owner!r} names a symbol {symbol!r}, the name of the "
                f"{description} `{symbol}` a deduction provides; both are "
                "values below the deduction",
                _REPLACEMENT,
            )
    return ()


_HEAD = b"""import std.semiring

object Domain : FinSet 1

"""

FEATURE = Feature(
    name="reserved_symbols",
    file_collectors=(_refuse_reserved_symbols,),
    probes=(
        IdentityProbe(
            name="symbols-beside-families-and-helpers",
            source=_HEAD
            + b"""deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, W, goal, derive
    rule r : need |- done
""",
        ),
    ),
    cuts=(
        Cut(
            name="declared-atom",
            source=_HEAD
            + b"""deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, run
    rule r : need |- done
""",
            line=6,
            column=23,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="applied-symbol",
            source=_HEAD
            + b"""deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    rule r : need(X) |- closure(X)
""",
            line=7,
            column=25,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="item-constructor-of-a-signature",
            source=_HEAD
            + b"""deduction signature Steps
    atoms need
    constructor weighted_nil : Item -> Item
""",
            line=7,
            column=17,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="binder",
            source=_HEAD
            + b"""deduction signature Steps
    atoms need
    binders show
""",
            line=7,
            column=13,
            replacement=_REPLACEMENT,
        ),
    ),
)
