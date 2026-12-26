"""The field of rationals as an exact member of the algebra hierarchy."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
import torch

from quivers.core.algebras import REAL, RealAlgebra, Ring, Semifield, Semiring
from quivers.core.rationals import RATIONAL, RationalAlgebra, as_rational
from quivers.core.exact import RationalTensor, exact_value, rational

SAMPLE = (Fraction(0), Fraction(1), Fraction(-2, 3), Fraction(5, 7), Fraction(1, 10))
"""The elements every law is checked on, all pairs and triples: 125 triples."""


def _element(value: Fraction) -> RationalTensor:
    return rational(value)


def test_the_rational_algebra_is_a_field_of_the_hierarchy() -> None:
    assert isinstance(RATIONAL, RationalAlgebra)
    assert isinstance(RATIONAL, Semiring | Semifield | Ring)
    assert isinstance(RATIONAL, RealAlgebra)
    assert RATIONAL.name == "Rational"
    assert RATIONAL.proof is not None
    assert RATIONAL.proof.argument == "semantics/algebras.md#proof-rational"


@pytest.mark.parametrize(("a", "b", "c"), list(product(SAMPLE, repeat=3)))
def test_semiring_laws_hold_exactly(a: Fraction, b: Fraction, c: Fraction) -> None:
    x, y, z = _element(a), _element(b), _element(c)
    plus = RATIONAL.join_pair
    times = RATIONAL.tensor_op
    assert exact_value(plus(plus(x, y), z)) == exact_value(plus(x, plus(y, z)))
    assert exact_value(times(times(x, y), z)) == exact_value(times(x, times(y, z)))
    assert exact_value(plus(x, y)) == exact_value(plus(y, x))
    assert exact_value(times(x, y)) == exact_value(times(y, x))
    assert exact_value(times(x, plus(y, z))) == exact_value(
        plus(times(x, y), times(x, z))
    )
    assert exact_value(plus(x, rational(RATIONAL.zero))) == a
    assert exact_value(times(x, rational(RATIONAL.unit))) == a
    assert exact_value(RATIONAL.subtract(plus(x, y), y)) == a
    if b != 0:
        assert exact_value(RATIONAL.divide(times(x, y), y)) == a


def test_operations_return_exact_tensors_from_any_operands() -> None:
    floats = torch.tensor([0.1, 0.2], dtype=torch.float64)
    total = RATIONAL.join(floats, 0)
    assert isinstance(total, RationalTensor)
    assert exact_value(total) == Fraction(3, 10)
    assert float(REAL.join(floats, 0)) != 0.3
    assert exact_value(RATIONAL.tensor_op(torch.tensor(3), floats)) == (
        Fraction(3, 10),
        Fraction(3, 5),
    )
    assert exact_value(as_rational(torch.tensor([True, False]))) == (
        Fraction(1),
        Fraction(0),
    )


def test_a_markov_chain_composes_exactly() -> None:
    step = rational(
        [[Fraction(1, 3), Fraction(2, 3)], [Fraction(1, 2), Fraction(1, 2)]]
    )
    two = RATIONAL.join(RATIONAL.tensor_op(step.unsqueeze(2), step.unsqueeze(0)), 1)
    assert exact_value(two) == (
        (Fraction(4, 9), Fraction(5, 9)),
        (Fraction(5, 12), Fraction(7, 12)),
    )
    assert exact_value(two.sum(dim=1)) == (Fraction(1), Fraction(1))


def test_division_by_the_zero_is_refused() -> None:
    with pytest.raises(ZeroDivisionError):
        RATIONAL.divide(rational(1), rational(0))


def test_membership_is_rationality() -> None:
    assert bool(RATIONAL.contains(rational([Fraction(1, 3)])).all())
    assert bool(RATIONAL.contains(torch.tensor([1, 2])).all())
    finite = RATIONAL.contains(torch.tensor([0.5, float("inf"), float("nan")]))
    assert finite.tolist() == [True, False, False]


def test_exact_index_select_accepts_long_indices_without_truncating() -> None:
    values = rational([Fraction(1, 3), Fraction(2, 5)])
    indices = torch.tensor([1, 0, 1], dtype=torch.long)
    assert exact_value(values.index_select(0, indices)) == (
        Fraction(2, 5),
        Fraction(1, 3),
        Fraction(2, 5),
    )
    # On wasm32 an unchecked narrowing conversion would select entry zero.
    with pytest.raises((IndexError, OverflowError)):
        values.index_select(0, torch.tensor([2**32], dtype=torch.long))


def test_infinities_are_outside_the_rational_field() -> None:
    endpoints = rational([float("-inf"), 0, float("inf")])
    assert RATIONAL.contains(endpoints).tolist() == [False, True, False]
    with pytest.raises(ArithmeticError, match="not a rational"):
        RATIONAL.join_pair(endpoints, rational(1))
