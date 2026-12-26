"""``D.closure`` and ``D.goals`` list the items of one round by structure.

Both queries list a chart's items by the round in which each first enters
the chart. At v0.97.0 the items of one round followed the order of the
caller's facts, then the order the rules are declared in and the order of
their premises. At the target they follow the items alone: the constructors
in the order the deduction declares them, then the fields from left to
right. The items and their weights are the same, so only a program that
reads a position of the list, its first item say, can answer differently.

No rewrite gives the released order back, and it was no part of what either
query states, so the hop leaves the file as written and notes each place it
reads a query. A query is a computation, whose result a step binds before
anything reads it, so the note does not try to say whether the order matters
to the steps that follow.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    line_column,
)
from quivers.cli.migrations._unit import FileContext
from quivers.dsl.deduction_interface import FACT_QUERIES

__all__: list[str] = []


def site_bound(view: SchemaView) -> int:
    """The sites this feature can rewrite in a file.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the file.

    Returns
    -------
    int
        Zero: the feature only notes.
    """
    return 0


def listings(view: SchemaView, context: FileContext) -> list[Edit]:
    """Note each place a file reads the items of a chart in order.

    Parameters
    ----------
    view : SchemaView
        The target revision's parse of the migrated file.
    context : FileContext
        The unit, whose module system says which names are a deduction's
        queries, and the file's notes.

    Returns
    -------
    list[Edit]
        Nothing.

    Raises
    ------
    MigrationError
        If a file that writes a query's name does not resolve.
    """
    if not any(
        view.kind(vertex.id) == "identifier"
        and view.text(vertex.id).rpartition(".")[2] in FACT_QUERIES
        for vertex in view.schema.vertices
    ):
        return []
    for offset, query in context.unit.deduction_members(context.path, FACT_QUERIES):
        line, column = line_column(view.source, offset)
        context.note(
            line,
            column,
            f"`{query}` lists the items that enter the chart in one round by their "
            "structure: constructors in the order the deduction declares them, then "
            "fields from left to right; v0.97.0 listed them in the order of the facts "
            "and of the rules; the items and their weights are the same, so check "
            "only code that reads a position of the list",
        )
    return []


FEATURE = Feature(
    name="chart_listing_order",
    unit_collectors=(listings,),
    site_bound=site_bound,
    probes=(
        IdentityProbe(
            name="closure-of-two-facts",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Counting] : Domain -> Domain [start=c]
    atoms c, b, a
    rule r1 : a |- b
    rule r2 : b |- c

define items() : D.WeightedItems !{} =
    let fs = D.weighted_cons(D.b, 2, D.weighted_cons(D.a, 3, D.weighted_nil))
    D.closure(fs)
""",
        ),
    ),
)
