"""A refused case of a fold is reported with its constructor.

A derived fold numbers its parameters, so the refusal names the constructor
the case is for, in the whole recursive group and at the fold a deduction
provides over its weighted facts.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

GROUP = """family Tree : Type deriving (Fold)
    constructor Leaf : Int -> Tree
    constructor Node : Forest -> Tree

family Forest : Type
    constructor Empty : Forest
    constructor Grow : Tree, Forest -> Forest

define leaf(n : Int) : LEAF !{} =
    return ONE

define node(n : Int) : Int !{} =
    return n

define empty(u : Unit) : Int !{} =
    return 0

define grow(parts : Int * Int) : GROW !{} =
    return TWO

define leaves(t : Tree) : Int !{} =
    Tree.fold[Int, Int](leaf, node, empty, grow, t)
"""

FACTS = """import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a
    rule start : |- a

define none(u : Unit) : Int !{} =
    return 0

define more(cell : D.Item * Bool * Int) : String !{} =
    return ""

define count(facts : D.WeightedItems) : Int !{} =
    D.WeightedItems.fold[Int](none, more, facts)
"""


def _refusal(source: str) -> str:
    """The refusal of a program.

    Parameters
    ----------
    source : str
        The program.

    Returns
    -------
    str
        Its text.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-call"
    return str(raised.value)


def _group(leaf: tuple[str, str], grow: tuple[str, str]) -> str:
    """The group's program with the result type and value of two cases."""
    text = GROUP.replace("LEAF", leaf[0]).replace("ONE", leaf[1])
    return text.replace("GROW", grow[0]).replace("TWO", grow[1])


def test_a_case_of_a_derived_fold_is_reported_with_its_constructor() -> None:
    """The first case is of the family's own constructor and the last of
    another member's. Mutation caught: a parameter's number, or the
    constructors of the family alone."""
    text = _refusal(_group(("String", '""'), ("Int", "1")))
    assert "got Int -> String, for the case of constructor 'Leaf'" in text
    text = _refusal(_group(("Int", "1"), ("String", '""')))
    assert (
        "got Product2[Int, Int] -> String, for the case of constructor 'Grow'" in text
    )
    assert "algebra" not in text
    loads(_group(("Int", "1"), ("Int", "1")))


def test_a_container_s_constructors_are_no_cases() -> None:
    """The fold acts through a container of another module and takes no case
    for it. Mutation caught: every family the fields reach counted."""
    text = _refusal("""import std.data as D

family Rose : Type deriving (Fold)
    constructor Bud : Rose
    constructor Bloom : D.List[Rose] -> Rose

define bud(u : Unit) : Int !{} =
    return 0

define bloom(parts : D.List[Int]) : String !{} =
    return ""

define petals(r : Rose) : Int !{} =
    Rose.fold[Int](bud, bloom, r)
""")
    assert "for the case of constructor 'Bloom'" in text


def test_the_value_folded_is_no_case() -> None:
    text = _refusal(
        _group(("Int", "1"), ("Int", "1")).replace("empty, grow, t)", "empty, grow, 1)")
    )
    assert "argument 4: expected Tree, got Int, for its parameter 'x'" in text


def test_a_case_of_a_deduction_s_fact_fold_is_reported_with_its_constructor() -> None:
    assert "for the case of constructor 'D.weighted_cons'" in _refusal(FACTS)
