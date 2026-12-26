"""The hop notes every place a program reads a chart's items in order."""

from __future__ import annotations

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._unit import FileContext, MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.chart_listing_order import (
    FEATURE,
    listings,
    site_bound,
)
from quivers.dsl import loads
from quivers.qiec.evaluator import RuntimeConstructor, HeldValue

HEADER = """import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Counting] : Domain -> Domain [start=ok]
    atoms ok, d, c, b, a, z, y
    rule r1 : a |- b
    rule r2 : b |- c
    rule r3 : c |- d
    rule r4 : y |- d
    rule g1 : d |- ok(d)
    rule g2 : y |- ok(y)
    rule g3 : c |- ok(c)
    rule g4 : a |- ok(a)
    rule r5 : y |- z

define facts() : D.WeightedItems !{} =
    return D.weighted_cons(D.y, 2, D.weighted_cons(D.a, 3, D.weighted_nil))
"""

STEPS = """import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms b, a
    rule r1 : a |- b

"""


def _noted(text: str) -> list[tuple[int, int, str]]:
    """The line, column and query of each note of a source that checks."""
    source = text.encode("utf-8")
    unit = MigrationUnit.of((("chart.qvr", source),))
    assert unit.checked("chart.qvr").failure is None
    context = FileContext(unit=unit, path="chart.qvr", notes=[])
    view = SchemaView(parse_validated_source("HEAD", source), source)
    assert listings(view, context) == []
    return [
        (note.line, note.column, note.message.split("`")[1]) for note in context.notes
    ]


def _place(text: str, written: str) -> tuple[int, int, str]:
    """Where a source writes a query, with the query's name."""
    before = text[: text.index(written)]
    line = before.count("\n") + 1
    return line, len(before) - before.rfind("\n"), written.rpartition(".")[2]


@pytest.mark.parametrize(
    ("text", "written"),
    [
        (
            HEADER
            + """
define all() : D.WeightedItems !{} =
    let fs <- facts()
    let found <- D.closure(fs)
    D.goals(found)
""",
            ("D.closure", "D.goals"),
        ),
        (
            HEADER
            + """
define all() : D.WeightedItems !{} =
    let settle = D.closure
    let fs <- facts()
    let found <- settle(fs)
    return found
""",
            ("D.closure",),
        ),
        (
            """import std.semiring

module M
    export object Domain : FinSet 1
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=b]
        atoms b, a
        rule r1 : a |- b

module N = M

define f(fs : M.D.WeightedItems) : M.D.WeightedItems !{} =
    let found <- N.D.goals(fs)
    M.D.closure(found)
""",
            ("N.D.goals", "M.D.closure"),
        ),
        (
            STEPS
            + """define all(module G : Deduction extends Steps, fs : G.WeightedItems) : G.WeightedItems !{} =
    G.closure(fs)
""",
            ("G.closure",),
        ),
        (
            STEPS
            + """module Runs(H : Deduction extends Steps)
    export define every(fs : H.WeightedItems) : H.WeightedItems !{} =
        H.goals(fs)
""",
            ("H.goals",),
        ),
    ],
    ids=["calls", "as-a-value", "nested-and-aliased", "template", "functor"],
)
def test_each_read_of_a_query_is_noted_where_it_is(
    text: str, written: tuple[str, ...]
) -> None:
    assert _noted(text) == [_place(text, item) for item in written]


@pytest.mark.parametrize(
    "text",
    [
        """module M
    export define closure(x : Int) : Int !{} =
        return x

define f() : Int !{} =
    M.closure(3)
""",
        """signature Closing
    define closure(x : Int) : Int !{}

module Twice(C : Closing)
    export define twice(x : Int) : Int !{} =
        let y <- C.closure(x)
        C.closure(y)
""",
        """define goals(x : Int) : Int !{} =
    return x

define f() : Int !{} =
    goals(3)
""",
        """family Marks : Type
    constructor goals : String -> Marks

define f() : Marks !{} =
    return Marks.goals("a")
""",
        HEADER,
    ],
    ids=["module", "signature", "own-computation", "constructor", "no-query"],
)
def test_another_declaration_of_the_name_is_not_noted(text: str) -> None:
    assert _noted(text) == []


def test_the_hop_leaves_the_file_and_says_what_changed() -> None:
    source = FEATURE.probes[0].source
    result = hop.migrate_unit(MigrationUnit.of((("chart.qvr", source),)))
    assert [item.source for item in result.files] == [source]
    assert [(note.path, note.line, note.column) for note in result.notes] == [
        ("chart.qvr", 12, 5)
    ]
    message = result.notes[0].message
    assert "constructors in the order the deduction declares them" in message
    assert "the items and their weights are the same" in message
    assert site_bound(SchemaView(parse_validated_source("HEAD", source), source)) == 0


def _weights(cell: HeldValue) -> list[int]:
    """The weights of a weighted list, from its first cell."""
    found: list[int] = []
    while isinstance(cell, RuntimeConstructor) and cell.fields:
        _item, weight, cell = cell.fields
        assert isinstance(weight, torch.Tensor)
        found.append(int(weight))
    return found


@pytest.mark.parametrize(
    ("query", "listed"),
    [
        (
            "closure",
            [3, 2, 3, 2, 5, 3, 2, 5, 3, 3],
        ),
        ("goals", [3, 2, 5, 3]),
    ],
)
def test_the_order_and_the_weights_are_the_ones_the_note_states(
    query: str, listed: list[int]
) -> None:
    """v0.97 listed the same weights: 2 3 3 5 2 3 2 3 5 3, and 2 3 5 3."""
    program = loads(
        HEADER
        + f"""
define listing() : D.WeightedItems !{{}} =
    let fs <- facts()
    D.{query}(fs)
"""
    )
    assert _weights(program.run("listing").value) == listed
