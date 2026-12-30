"""A constructor without arguments is a term wherever a rule writes one.

Every constructor of a family of constants stands in a premise, a
conclusion, a side condition and a view pattern. Each rule is asked, at each
constructor, whether it derives its goal, on the forward closure and on
certificate search.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

WAYS = ("North", "South", "East")

HEADER = """import std.semiring

object Domain : FinSet 1

family Way : Type deriving (Eq, Show)
    constructor North : Way
    constructor South : Way
    constructor East : Way
"""

DIRECT = (
    HEADER
    + """
deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms done
    constructor seen : Way -> Item
    constructor premised : Way -> Item
    constructor concluded : Way, Way -> Item
    constructor sided : Way, Way -> Item
"""
    + "".join(
        f"""    rule premise_{way} : seen({way}) |- premised({way})
    rule conclusion_{way} : seen(X) |- concluded(X, {way})
    rule side_{way} : seen(X) |- sided(X, {way}) when not (X == {way})
"""
        for way in WAYS
    )
)

VIEWED = (
    HEADER
    + """
signature Turns
    family Turn : Type
    define view(a : Turn) : Way !{}

module Reader(F : Turns)
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=done]
        atoms done
        constructor seen : F.Turn -> Item
        constructor read : Way -> Item
"""
    + "".join(f"        rule view_{way} : seen({way}) |- read({way})\n" for way in WAYS)
    + """
module Turned
    export family Turn : Type deriving (Eq, Show)
        constructor Spin : Way, Int -> Turn
    export define view(a : Turn) : Way !{} =
        case a
            Spin(w, n) =>
                return w

module Read = Reader(Turned)
"""
)

QUERIES = """
define holds(rows : G.WeightedItems, wanted : G.Item) : Bool !{} =
    case rows
        G.weighted_nil =>
            return false
        G.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define closed_under(facts : G.WeightedItems, wanted : G.Item) : Bool !{} =
    let rows <- G.closure(facts)
    holds(rows, wanted)

define proved(facts : G.WeightedItems, wanted : G.Item) : Bool !{} =
    let result <- G.Certificate.search(facts, wanted, 50, 10000, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
"""


def _asked(goals: Mapping[str, tuple[str, str, bool]]) -> str:
    """The tests asking for each goal on both engines.

    Parameters
    ----------
    goals : Mapping[str, tuple[str, str, bool]]
        By title, the one fact given, the goal, and whether it follows.

    Returns
    -------
    str
        The computations and tests.
    """
    parts = []
    for number, (title, (fact, goal, follows)) in enumerate(goals.items()):
        for engine in ("closed_under", "proved"):
            name = f"{engine}_{number}"
            parts.append(
                f"""
define {name}() : Bool !{{}} =
    let facts = G.weighted_cons(G.{fact}, true, G.weighted_nil)
    {engine}(facts, G.{goal})

test "{title}, {engine}" =
    expect {name}() == {str(follows).lower()}
"""
            )
    return "".join(parts)


def _outcomes(source: str) -> dict[str, str]:
    """Each QVR test's outcome in a source.

    Parameters
    ----------
    source : str
        The module's text.

    Returns
    -------
    dict[str, str]
        The status of each test, by title.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize("given", WAYS)
def test_a_constant_is_a_term_in_every_part_of_a_rule(given: str) -> None:
    goals: dict[str, tuple[str, str, bool]] = {}
    for written in WAYS:
        fact = f"seen({given})"
        goals[f"premise {written}"] = (fact, f"premised({written})", given == written)
        goals[f"conclusion {written}"] = (fact, f"concluded({given}, {written})", True)
        goals[f"side condition {written}"] = (
            fact,
            f"sided({given}, {written})",
            given != written,
        )
    outcomes = _outcomes(DIRECT + QUERIES + _asked(goals))
    assert len(outcomes) == 18
    assert set(outcomes.values()) == {"passed"}, outcomes


@pytest.mark.parametrize("given", WAYS)
def test_a_constant_is_a_view_pattern(given: str) -> None:
    goals = {
        f"view {written}": (
            f"seen(Turned.Spin({given}, 2))",
            f"read({written})",
            given == written,
        )
        for written in WAYS
    }
    outcomes = _outcomes(VIEWED + (QUERIES + _asked(goals)).replace("G.", "Read.D."))
    assert len(outcomes) == 6
    assert set(outcomes.values()) == {"passed"}, outcomes
