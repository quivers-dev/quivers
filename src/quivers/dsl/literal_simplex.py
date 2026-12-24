"""Probability vectors written as literals, judged against the simplex exactly.

A parameter whose registry constraint is ``simplex`` (the ``probs`` of
``Categorical``, ``Multinomial``, ``OneHotCategorical`` and
``RelaxedOneHotCategorical``) takes a point of the probability simplex. A
vector the source writes as literals is a vector of exact rationals: each
decimal stands for the rational it writes (``0.1`` is ``1/10``), as it does
in an exact run (`quivers.core.exact.decimal_fraction`). Such a vector is a
point of the simplex exactly when its entries are nonnegative and each row
along its last axis sums to one, so a vector off it is refused when the
module is checked, at the argument, with ``qiec-simplex``. A vector a
program computes or reads is checked when the program runs
(`quivers._simplex`), within the tolerance its numbers allow.
"""

from __future__ import annotations

from fractions import Fraction

from quivers.core.exact import decimal_fraction
from quivers.dsl.ast_nodes import (
    DrawArgList,
    DrawArgScalar,
    LetExprList,
    LetExprLiteral,
    LetExprNode,
    LetExprUnaryOp,
)

SIMPLEX_CODE = "qiec-simplex"
"""The diagnostic code of a written probability vector off the simplex."""

type Rows = tuple[tuple[Fraction, ...], ...]
"""The rows of a literal vector or array along its last axis."""


def draw_literal_rows(value: DrawArgList) -> Rows | None:
    """The rows of a draw argument written as a literal vector or array.

    Parameters
    ----------
    value : DrawArgList
        A step's or a kernel initializer's list argument.

    Returns
    -------
    Rows | None
        Each innermost list's entries, exactly; ``None`` when an entry is
        not a number, or the literal is ragged, mixing numbers and lists.
    """
    if all(isinstance(item, DrawArgScalar) for item in value.items):
        return (
            tuple(
                _exact(item.value)
                for item in value.items
                if isinstance(item, DrawArgScalar)
            ),
        )
    rows: list[tuple[Fraction, ...]] = []
    for item in value.items:
        inner = draw_literal_rows(item) if isinstance(item, DrawArgList) else None
        if inner is None:
            return None
        rows.extend(inner)
    return tuple(rows)


def expression_literal_rows(value: LetExprList) -> Rows | None:
    """The rows of an expression written as a literal vector or array.

    A negated literal, ``-0.2``, is a literal.

    Parameters
    ----------
    value : LetExprList
        A family application's list argument.

    Returns
    -------
    Rows | None
        Each innermost list's entries, exactly; ``None`` when an entry is
        not a number, or the literal is ragged, mixing numbers and lists.
    """
    numbers = tuple(_expression_number(item) for item in value.items)
    if value.items and all(number is not None for number in numbers):
        return (tuple(number for number in numbers if number is not None),)
    rows: list[tuple[Fraction, ...]] = []
    for item in value.items:
        inner = expression_literal_rows(item) if isinstance(item, LetExprList) else None
        if inner is None:
            return None
        rows.extend(inner)
    return tuple(rows)


def off_simplex(family: str, parameter: str, rows: Rows) -> str | None:
    """Why a written probability vector is not a point of the simplex.

    Parameters
    ----------
    family : str
        The family as written.
    parameter : str
        The parameter.
    rows : Rows
        The vector's rows along its last axis.

    Returns
    -------
    str | None
        The refusal, naming the first negative entry or the first row
        whose sum is not one, exactly; ``None`` when every row is a point.
    """
    for row in rows:
        negative = next((entry for entry in row if entry < 0), None)
        if negative is not None:
            return (
                f"{family} {parameter} must be a point of the probability "
                f"simplex: the entry {exact_text(negative)} is negative"
            )
        total = sum(row, Fraction(0))
        if total != 1:
            return (
                f"{family} {parameter} must be a point of the probability "
                f"simplex: its entries sum to {exact_text(total)}, not one; pass "
                "unnormalized weights as logits, or divide them by their sum"
            )
    return None


def exact_text(value: Fraction) -> str:
    """A rational as a diagnostic writes it: its decimal, and the fraction.

    Parameters
    ----------
    value : Fraction
        The number.

    Returns
    -------
    str
        ``1/2`` is ``0.5 (exactly 1/2)``; an integer is itself; a rational
        with no finite decimal expansion is the fraction alone.
    """
    if value.denominator == 1:
        return str(value.numerator)
    remainder = value.denominator
    for prime in (2, 5):
        while remainder % prime == 0:
            remainder //= prime
    if remainder != 1:
        return str(value)
    return f"{_decimal_text(value)} (exactly {value})"


def _decimal_text(value: Fraction) -> str:
    """The finite decimal expansion of a rational that has one.

    Parameters
    ----------
    value : Fraction
        A rational whose denominator has no prime factor but 2 and 5.

    Returns
    -------
    str
        Its decimal digits, exactly.
    """
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    places = 0
    while (magnitude * 10**places).denominator != 1:
        places += 1
    digits = str((magnitude * 10**places).numerator).rjust(places + 1, "0")
    whole, fraction = digits[: len(digits) - places], digits[len(digits) - places :]
    return f"{sign}{whole}.{fraction}" if places else f"{sign}{whole}"


def _exact(value: int | float) -> Fraction:
    """A written number as the rational it writes.

    Parameters
    ----------
    value : int | float
        The parsed literal.

    Returns
    -------
    Fraction
        The integer, or the shortest decimal that rounds to the float.
    """
    return decimal_fraction(value) if isinstance(value, float) else Fraction(value)


def _expression_number(item: LetExprNode) -> Fraction | None:
    """A literal number in an expression, negated or not, exactly.

    Parameters
    ----------
    item : LetExprNode
        An entry of a list.

    Returns
    -------
    Fraction | None
        Its value, or ``None`` when it is not a literal number.
    """
    if isinstance(item, LetExprLiteral):
        return _exact(item.value)
    if isinstance(item, LetExprUnaryOp) and item.op == "-":
        inner = _expression_number(item.operand)
        return None if inner is None else -inner
    return None


__all__ = [
    "Rows",
    "SIMPLEX_CODE",
    "draw_literal_rows",
    "exact_text",
    "expression_literal_rows",
    "off_simplex",
]
