"""Sums, differences and negative numbers written in an item's arguments.

An argument of an item writes `I - J`, `I + J - 1`, `1 + I`, `S + "s"` and
`-1`. These tests pin what each parses to, that emission writes it back,
that parentheses keep the grouping, and that the forms parse only in an
argument.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    ObjectCoproduct,
    ObjectEffectApply,
    ObjectExpr,
    ObjectNegated,
    ObjectOffset,
    ObjectText,
    TypeName,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError, parse

SOURCE = """object Point : FinSet 1

deduction Sums : Point -> Point
    constructor number : Int -> Item
    rule step : number(I), number(J) |- number({argument})
"""


def _argument(source: str) -> ObjectExpr:
    """The conclusion's argument in a source built from ``SOURCE``."""
    (deduction,) = (
        item for item in parse(source).statements if isinstance(item, DeductionDecl)
    )
    conclusion = deduction.rules[0].conclusion
    assert isinstance(conclusion, ObjectEffectApply)
    return conclusion.args[0]


def _shape(expr: ObjectExpr) -> str:
    """An expression with its grouping explicit and no source positions."""
    if isinstance(expr, TypeName):
        return expr.name
    if isinstance(expr, ObjectText):
        return f"text {expr.value}"
    if isinstance(expr, ObjectOffset):
        return f"offset({expr.variable}, {expr.offset})"
    if isinstance(expr, ObjectNegated):
        return f"neg({_shape(expr.value)})"
    assert isinstance(expr, ObjectCoproduct)
    return f"sum({', '.join(map(_shape, expr.components))})"


@pytest.mark.parametrize(
    ("argument", "shape"),
    [
        ("I + 1", "offset(I, 1)"),
        ("I + J", "sum(I, J)"),
        ("I - J", "sum(I, neg(J))"),
        ("I - 1", "sum(I, neg(1))"),
        ("-1", "neg(1)"),
        ("I + -1", "sum(I, neg(1))"),
        ("I - -1", "sum(I, neg(neg(1)))"),
        ("I + J - 1", "sum(I, J, neg(1))"),
        ("I + J + 1", "sum(I, J, 1)"),
        ("I + 1 + J", "sum(I, 1, J)"),
        ("I - J + 1", "sum(I, neg(J), 1)"),
        ("1 + I", "sum(1, I)"),
        ("10 - I", "sum(10, neg(I))"),
        ("I - (J - 1)", "sum(I, neg(sum(J, neg(1))))"),
        ("I - (J + 1)", "sum(I, neg(offset(J, 1)))"),
        ("I - (J + K)", "sum(I, neg(sum(J, K)))"),
        ('S + "s"', "sum(S, text s)"),
        ('"un" + S', "sum(text un, S)"),
    ],
)
def test_an_argument_parses_and_is_written_back(argument: str, shape: str) -> None:
    source = SOURCE.format(argument=argument)
    assert _shape(_argument(source)) == shape
    emitted = module_to_source(parse(source))
    assert _shape(_argument(emitted)) == shape
    assert module_to_source(parse(emitted)) == emitted


@pytest.mark.parametrize("argument", ["-I", "I -", "- I + J", "(-)"])
def test_a_minus_without_an_operand_it_takes_is_refused(argument: str) -> None:
    with pytest.raises(ParseError):
        parse(SOURCE.format(argument=argument))


def test_a_conclusion_outside_an_argument_takes_no_difference() -> None:
    with pytest.raises(ParseError):
        parse(SOURCE.replace("number({argument})", "number(I) - 1"))
