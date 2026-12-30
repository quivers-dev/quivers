"""A deduction has no family of chart cells to name.

At v0.98.0 a deduction ``D`` that a chart computes generated the family
``D.Chart``, whose values ``D.chart_nil`` and ``D.chart_cons`` held one
weight and one count of derivations for each item while the chart was
iterated. The target settles the chart in one query and generates no such
family. No query of v0.98.0 took or answered one, so there is nothing at the
target for a reference to it to become, and the hop refuses the file at the
reference. The weighted items a chart holds are listed by ``D.closure``, as a
``D.WeightedItems``.

As in `quivers.cli.migrations.v0_96_0_to_v0_97_0.hidden_helpers`, a reference
``D.m`` is read this way only where the file shows every name ``m`` can take.
An atom named ``Chart`` stood beside the family and still stands: it is read
where a value is, and the family was read in a type. A deduction declared
elsewhere is left to the checker.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    refusal,
)
from quivers.cli.migrations.v0_96_0_to_v0_97_0._deductions import FileDeductions
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names

__all__: list[str] = []

RETIRED_MEMBERS: frozenset[str] = frozenset({"Chart", "chart_nil", "chart_cons"})
"""The family of chart cells and its two constructors."""


def _replacement(deduction: str) -> str:
    """What to write in place of the chart cells.

    Parameters
    ----------
    deduction : str
        The deduction's name.

    Returns
    -------
    str
        The replacement text of the refusal.
    """
    return (
        f"`{deduction}.WeightedItems`, whose values `{deduction}.closure` lists, "
        "for a deduction's items with their weights"
    )


def _chart_cells(view: SchemaView) -> tuple[Edit, ...]:
    """Refuse the first reference to a chart family of the file's deductions.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    tuple[Edit, ...]
        Empty: the feature rewrites nothing.

    Raises
    ------
    MigrationError
        At the first such reference.
    """
    deductions = FileDeductions(view)
    if not deductions.closed:
        return ()
    names = analyze_names(ParseTree(view.schema, view.source))
    for use in sorted((*names.occurrences, *names.nested), key=lambda item: item.start):
        head, _, member = use.text.partition(".")
        if (
            use.local
            or use.role != "reference"
            or head not in deductions.closed
            or member not in RETIRED_MEMBERS
            or (member in deductions.labels and use.parent_kind != "qiec_type_name")
        ):
            continue
        raise refusal(
            view,
            use.start,
            f"{use.text!r} names the family of chart cells of the deduction "
            f"{head!r}, which the target does not generate",
            _replacement(head),
        )
    return ()


_DEDUCTION = b"""import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    rule r : need |- done
"""

FEATURE = Feature(
    name="deduction_charts",
    file_collectors=(_chart_cells,),
    probes=(
        IdentityProbe(
            name="weighted-items",
            source=_DEDUCTION
            + b"""
define none() : G.WeightedItems !{} =
    return G.weighted_nil
""",
        ),
        IdentityProbe(
            name="atom-named-as-the-family",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms Chart, done
    rule r : Chart |- done

define held() : G.Item !{} =
    return G.Chart
""",
        ),
    ),
    cuts=(
        Cut(
            name="chart-family",
            source=_DEDUCTION
            + b"""
define kept(cells : G.Chart) : G.Chart !{} =
    return cells
""",
            line=9,
            column=21,
            replacement=_replacement("G"),
        ),
        Cut(
            name="chart-end",
            source=_DEDUCTION
            + b"""
define empty() : Bool !{} =
    let cells = G.chart_nil
    return true
""",
            line=10,
            column=17,
            replacement=_replacement("G"),
        ),
    ),
)
