"""A certificate search of released source states the released order."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import SEMANTIC_HOPS, v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import (
    Cut,
    IdentityProbe,
    RewriteExample,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_98_0_to_v0_99_0.search_orders import FEATURE
from quivers.dsl import QiecDiagnosticError, loads

HEADER = "import std.semiring\n\nobject Domain : FinSet 1\n\n"
STEPS = """deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms p, q
    rule step : p |- q
"""


def _migrate(directory: Path, files: dict[str, str]) -> dict[str, str]:
    """Migrate files as one unit through the whole hop.

    Parameters
    ----------
    directory : Path
        Where to write them.
    files : dict[str, str]
        The released sources by file name.

    Returns
    -------
    dict[str, str]
        The migrated files by file name.
    """
    for name, source in files.items():
        (directory / name).write_text(source, encoding="utf-8")
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(
            tuple(
                (str(directory / name), source.encode())
                for name, source in files.items()
            )
        ),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return {Path(item.path).name: item.source.decode() for item in result.files}


def test_the_hop_lists_the_row_and_says_what_it_changes() -> None:
    """The row is one of the hop's, and its reason names the released order."""
    assert FEATURE in hop.FEATURES
    reason = SEMANTIC_HOPS[(hop.SOURCE_REVISION, hop.TARGET_REVISION)]
    assert "search_orders: " in reason and "SearchOrder.Earliest" in reason


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_another_computation_keeps_its_arguments(
    probe: IdentityProbe, tmp_path: Path
) -> None:
    source = probe.source.decode()
    assert _migrate(tmp_path, {"kept.qvr": source}) == {"kept.qvr": source}
    loads(source)


@pytest.mark.parametrize("example", FEATURE.rewrites, ids=lambda example: example.name)
def test_a_search_compiles_with_the_order_and_is_refused_without(
    example: RewriteExample, tmp_path: Path
) -> None:
    source = example.source.decode()
    migrated = _migrate(tmp_path, {"m.qvr": source})["m.qvr"]
    assert migrated == example.expected.decode()
    loads(migrated)
    with pytest.raises(QiecDiagnosticError, match="passes 4 argument.* takes 5"):
        loads(source)


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=lambda cut: cut.name)
def test_a_search_named_without_arguments_is_refused(cut: Cut, tmp_path: Path) -> None:
    with pytest.raises(MigrationError) as refused:
        _migrate(tmp_path, {"m.qvr": cut.source.decode()})
    assert f"line {cut.line}, column {cut.column}: " in str(refused.value)
    assert cut.replacement in str(refused.value)


LEXICAL = """object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms S, accepted, word
    rule finish : span(I, J, S) |- accepted(I, J)
    lexicon
        "word" : S = word
"""

BOUND = """deduction signature Steps
    atoms p, q
    rule step : p |- q

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

define reached(module K : Deduction[W = std.semiring.Boolean] extends Steps, goal : K.Item) : Bool !{} =
    let found <- K.Certificate.search(K.weighted_nil, goal, 10, 100)
    case found
        K.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""


@pytest.mark.parametrize(
    ("source", "call", "order"),
    [
        (
            "import std.semiring\n\n" + LEXICAL + "\n"
            "define found(goal : G.Item) : G.WitnessResult !{} =\n"
            '    G.Certificate.search[1](["word"], G.weighted_nil, goal, 10, 100)\n',
            "goal, 10, 100",
            "G.SearchOrder.Earliest",
        ),
        (
            HEADER + STEPS.replace("p |- q", "p |- q #[uses = steps]") + "\n"
            "define found(goal : D.Item, steps : Int) : D.WitnessResult !{} =\n"
            "    let r <- D.Certificate.search(D.weighted_nil, goal, 10, 100, steps)\n"
            "    return r\n",
            "goal, 10, 100, steps",
            "D.SearchOrder.Earliest",
        ),
        (HEADER + BOUND, "goal, 10, 100", "K.SearchOrder.Earliest"),
        (
            HEADER
            + "module Shelf\n"
            + "".join(f"    {line}\n" for line in f"export {STEPS}".splitlines())
            + "\ndefine found(goal : Shelf.D.Item) : Shelf.D.WitnessResult !{} =\n"
            "    Shelf.D.Certificate.search(\n"
            "        Shelf.D.weighted_nil,\n        goal,\n        10,\n        100,\n"
            "    )\n",
            "        100",
            "Shelf.D.SearchOrder.Earliest",
        ),
        (
            HEADER
            + "module Shelf\n"
            + "".join(f"    {line}\n" for line in f"export {STEPS}".splitlines())
            + "\nmodule S = Shelf\n\n"
            "define found(goal : S.D.Item) : S.D.WitnessResult !{} =\n"
            "    S.D.Certificate.search(S.D.weighted_nil, goal, 10, 100)\n",
            "goal, 10, 100",
            "S.D.SearchOrder.Earliest",
        ),
    ],
    ids=[
        "lexical",
        "budget",
        "bound",
        "nested-module",
        "module-alias",
    ],
)
def test_the_order_follows_every_other_argument(
    source: str, call: str, order: str, tmp_path: Path
) -> None:
    """A sentence comes first and a budget after the limits."""
    assert source.count(call) == 1
    migrated = _migrate(tmp_path, {"m.qvr": source})["m.qvr"]
    assert migrated == source.replace(call, f"{call}, {order}")
    loads(migrated)


def test_a_search_of_an_imported_deduction_is_rewritten(tmp_path: Path) -> None:
    library = HEADER + f"export {STEPS}"
    main = (
        "import Lib\n\ndefine found(goal : Lib.D.Item) : Lib.D.WitnessResult !{} =\n"
        "    Lib.D.Certificate.search(Lib.D.weighted_nil, goal, 10, 100)\n"
    )
    migrated = _migrate(tmp_path, {"Lib.qvr": library, "Main.qvr": main})
    assert migrated["Lib.qvr"] == library
    assert migrated["Main.qvr"] == main.replace(
        "10, 100", "10, 100, Lib.D.SearchOrder.Earliest"
    )
    loads(migrated["Main.qvr"], modules={"Lib": library})


LIBRARY = HEADER + f"export {STEPS}"
FOUND = """define found(goal : {0}.Item) : {0}.WitnessResult !{{}} =
    {0}.Certificate.search({0}.weighted_nil, goal, 10, 100)
"""


@pytest.mark.parametrize(
    ("opening", "deduction"),
    [
        ("import Lib\nopen Lib\n\n", "D"),
        ("import Lib\nopen Lib (D)\n\n", "D"),
        ("import Lib as L\n\n", "L.D"),
    ],
    ids=["opened", "opened-by-name", "imported-as"],
)
def test_a_deduction_is_followed_through_every_name_it_has(
    opening: str, deduction: str, tmp_path: Path
) -> None:
    main = opening + FOUND.format(deduction)
    migrated = _migrate(tmp_path, {"Lib.qvr": LIBRARY, "Main.qvr": main})
    assert migrated["Main.qvr"] == main.replace(
        "10, 100", f"10, 100, {deduction}.SearchOrder.Earliest"
    )
    loads(migrated["Main.qvr"], modules={"Lib": LIBRARY})


CALL = "D.Certificate.search(D.weighted_nil, {}, 10, 100)"
RESULT = "D.WitnessResult"
PLACES = {
    "bound": f"define f(g : D.Item) : {RESULT} !{{}} =\n"
    f"    let r <- {CALL.format('g')}\n    return r\n",
    "function-body": f"define f(g : D.Item) : {RESULT} !{{}} =\n"
    f"    let s = (x -> {CALL.format('x')})\n    s(g)\n",
    "argument": f"define same(r : {RESULT}) : {RESULT} !{{}} =\n    return r\n\n"
    f"define f(g : D.Item) : {RESULT} !{{}} =\n    same({CALL.format('g')})\n",
    "where": f"define f(g : D.Item) : {RESULT} !{{}} =\n    helper(g)\nwhere\n"
    f"    define helper(x : D.Item) : {RESULT} !{{}} =\n        {CALL.format('x')}\n",
    "test": f'test "t" =\n    expect {CALL.format("D.q")} == {RESULT}.Refuted\n',
    "example": f'example "t" =\n    expect {CALL.format("D.q")} == {RESULT}.Refuted\n',
    "functor": "deduction signature Steps\n    atoms p, q\n    rule step : p |- q\n\n"
    "module F(D : Deduction[W = std.semiring.Boolean] extends Steps)\n"
    f"    define f(g : D.Item) : {RESULT} !{{}} =\n        {CALL.format('g')}\n",
}


@pytest.mark.parametrize("place", PLACES)
def test_a_search_is_rewritten_wherever_it_is_called(
    place: str, tmp_path: Path
) -> None:
    """Every position in which the compiler accepts a call of the search."""
    source = HEADER + STEPS + "\n" + PLACES[place]
    assert source.count("10, 100)") == 1
    migrated = _migrate(tmp_path, {"m.qvr": source})["m.qvr"]
    assert migrated == source.replace("10, 100)", "10, 100, D.SearchOrder.Earliest)")
    loads(migrated)


def test_a_search_passed_to_a_computation_is_refused(tmp_path: Path) -> None:
    """Its caller applies a function of the released arguments."""
    source = (
        HEADER + STEPS + "\ndefine use("
        "f : (D.WeightedItems * D.Item * Int * Int -> D.WitnessResult)) "
        ": D.WitnessResult !{} =\n    f(D.weighted_nil, D.q, 10, 100)\n\n"
        "define f() : D.WitnessResult !{} =\n    use(D.Certificate.search)\n"
    )
    with pytest.raises(MigrationError, match="line 13, column 9: .* as a function"):
        _migrate(tmp_path, {"m.qvr": source})


QUOTED = (
    HEADER
    + STEPS
    + """
meta define gen() : SynDecl !{} =
    let one = ([|
        define found() : D.WitnessResult !{} =
            D.Certificate.search(D.weighted_nil, D.q, 10, 100)
    |] : SynDecl)
    return one

$gen()
"""
)


def test_a_quoted_search_is_refused_until_it_states_an_order(tmp_path: Path) -> None:
    with pytest.raises(MigrationError, match="line 12, column 13: quoted code calls"):
        _migrate(tmp_path, {"m.qvr": QUOTED})
    stated = QUOTED.replace("100)", "100, D.SearchOrder.Latest)")
    assert _migrate(tmp_path, {"m.qvr": stated})["m.qvr"] == stated
    loads(stated)


def test_a_search_named_by_a_string_is_noted(tmp_path: Path) -> None:
    source = (
        "meta define callee() : String !{} =\n"
        '    return "D.Certificate.search"\n\n'
        "meta define other() : String !{} =\n"
        '    return "the D.Certificate.search of D"\n'
    )
    path = tmp_path / "m.qvr"
    path.write_text(source, encoding="utf-8")
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), source.encode()),)),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    assert result.files[0].source == source.encode()
    assert [(note.line, note.column) for note in result.notes] == [(2, 12)]
    assert "takes the order" in result.notes[0].message


def test_an_order_a_name_holds_is_kept(tmp_path: Path) -> None:
    """A parameter and a binding of the family's type hold an order."""
    source = (
        HEADER
        + STEPS
        + """
define asked(goal : D.Item, order : D.SearchOrder) : D.WitnessResult !{} =
    D.Certificate.search(D.weighted_nil, goal, 10, 100, order)

define latest(goal : D.Item) : D.WitnessResult !{} =
    let last = D.SearchOrder.Latest
    D.Certificate.search(D.weighted_nil, goal, 10, 100, last)
"""
    )
    loads(source)
    assert _migrate(tmp_path, {"m.qvr": source})["m.qvr"] == source


def test_a_limit_a_name_holds_is_followed_by_the_order(tmp_path: Path) -> None:
    """The name's own binder counts, and not another's of the same name."""
    source = (
        HEADER
        + STEPS
        + """
define keep(last : D.SearchOrder) : D.SearchOrder !{} =
    return last

define found(goal : D.Item, last : Int) : D.WitnessResult !{} =
    D.Certificate.search(D.weighted_nil, goal, 10, last)
"""
    )
    migrated = _migrate(tmp_path, {"m.qvr": source})["m.qvr"]
    assert migrated == source.replace("10, last", "10, last, D.SearchOrder.Earliest")
    loads(migrated)


def test_an_order_already_stated_is_kept(tmp_path: Path) -> None:
    """A file the hop has written is not written again."""
    source = FEATURE.rewrites[0].source.decode()
    once = _migrate(tmp_path, {"m.qvr": source})["m.qvr"]
    assert _migrate(tmp_path, {"m.qvr": once})["m.qvr"] == once


def test_released_source_is_checked_with_the_order_it_searched_in() -> None:
    """A row of an earlier hop reads a program past its searches.

    A check of a released file reports what the release accepts, so a row that
    asks the compiler about another construct gets an answer.
    """
    source = FEATURE.rewrites[0].source
    unit = MigrationUnit.of((("m.qvr", source),))
    assert unit.at("v0.98.0").checked("m.qvr").failure is None
    refused = unit.checked("m.qvr").failure
    assert refused is not None and "takes 5" in refused
    generic = MigrationUnit.of((("m.qvr", (HEADER + BOUND).encode()),))
    assert generic.at("v0.98.0").checked("m.qvr").failure is None
    assert generic.checked("m.qvr").failure is not None
