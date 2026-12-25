"""Exact comparisons of finite values of recursive algebraic data types."""

import pytest

from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, dumps, loads, run_program


def test_recursive_equality_survives_a_wire_round_trip() -> None:
    checked = lower_flat_to_qiec(
        interpret_source(
            """\
family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Branch : Tree, Tree -> Tree

object Input : FinSet 1
object Output : Real 1

define same(x : Int, y : Int) : Bool !{} =
    let left = (Branch(Leaf(1), Branch(Leaf(2), Leaf(x))) : Tree)
    let right = (Branch(Leaf(1), Branch(Leaf(2), Leaf(y))) : Tree)
    let different = (Branch(Leaf(1), Leaf(x)) : Tree)
    return left == right && left != different && x == y

object Flags : Bool

export program compare(x : Int, y : Int) : Input -> Flags
    let result <- same(x, y)
    return result
"""
        )
    )
    assert isinstance(checked, QiecModule)
    restored = loads(dumps(checked))
    assert isinstance(restored, QiecModule)
    assert bool(run_program(restored, "compare", data={"x": 3, "y": 3}, sites={}).value)
    assert not bool(
        run_program(restored, "compare", data={"x": 3, "y": 4}, sites={}).value
    )


def test_structural_equality_rejects_a_family_with_inexact_fields() -> None:
    with pytest.raises(QiecDiagnosticError, match="exact discrete types"):
        lower_flat_to_qiec(
            interpret_source(
                """\
family Tree : Type
    constructor Leaf : Real -> Tree

export define compare(x : Real) : Bool !{} =
    let value = (Leaf(x) : Tree)
    return value == value
"""
            )
        )
