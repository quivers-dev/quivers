"""Exact comparisons of finite values of recursive algebraic data types."""

import pytest

from quivers.dsl import loads as load_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, dumps, loads, run_program


def test_structural_equality_compares_nested_values_and_survives_a_wire_round_trip() -> (
    None
):
    checked = load_source(
        """\
family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Branch : Tree * Tree -> Tree

object Input : FinSet 1
object Output : Real 1

export program compare(x : Int, y : Int) : Input -> Output
    let left = (Branch(Leaf(1), Branch(Leaf(2), Leaf(x))) : Tree)
    let right = (Branch(Leaf(1), Branch(Leaf(2), Leaf(y))) : Tree)
    let different = (Branch(Leaf(1), Leaf(x)) : Tree)
    let result = left == right && left != different && x == y
    return result
"""
    ).qiec
    assert isinstance(checked, QiecModule)
    restored = loads(dumps(checked))
    assert isinstance(restored, QiecModule)
    assert bool(run_program(restored, "compare", data={"x": 3, "y": 3}).value)
    assert not bool(run_program(restored, "compare", data={"x": 3, "y": 4}).value)


def test_structural_equality_rejects_a_family_with_inexact_fields() -> None:
    with pytest.raises(QiecDiagnosticError, match="exact discrete types"):
        load_source(
            """\
family Tree : Type
    constructor Leaf : Real -> Tree

object Input : FinSet 1
object Output : Real 1

export program compare(x : Real) : Input -> Output
    let value = (Leaf(x) : Tree)
    let result = value == value
    return result
"""
        )
