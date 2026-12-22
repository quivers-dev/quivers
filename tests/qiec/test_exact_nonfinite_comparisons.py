"""Exact runs compare rationals with infinities and NaN, as `isfinite` does.

`torch.isfinite` of a tensor decomposes into a comparison with an infinite
float, and a rational compares with an infinity or a NaN exactly. So the
primitives that validate their operands with it, `positive_parameter` and
`real_to_int`, run in exact numbers, and still refuse the values they
refuse in floating ones. A finite float that is not an integer is still
refused as an operand.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from quivers.core.exact import InexactOperation, RationalTensor
from quivers.dsl import loads
from quivers.qiec import ExecutionFailure, run_named
from quivers.qiec.numbers import NumberDomain

_SOURCE = """\
define positive(p : Real) : Real !{} =
    let checked = positive_parameter(p)
    return checked

define truncated(x : Real) : Int !{} =
    return int(x)
"""


def _run(name: str, value: Fraction) -> Fraction:
    """Run a computation of the module in exact numbers.

    Parameters
    ----------
    name : str
        The computation.
    value : Fraction
        Its argument.

    Returns
    -------
    Fraction
        Its value.
    """
    module = loads(_SOURCE).qiec
    assert module is not None
    result = run_named(module, name, (value,), numbers=NumberDomain.exact()).value
    if isinstance(result, RationalTensor):
        return Fraction(result.entries.item())
    assert isinstance(result, torch.Tensor)
    return Fraction(int(result.item()))


def test_a_positive_parameter_runs_in_exact_numbers() -> None:
    assert _run("positive", Fraction(1, 2)) == Fraction(1, 2)


@pytest.mark.parametrize("value", [Fraction(0), Fraction(-1, 3)])
def test_a_parameter_that_is_not_positive_is_still_refused(value: Fraction) -> None:
    with pytest.raises(ExecutionFailure, match="positive_parameter requires"):
        _run("positive", value)


def test_a_rational_truncates_to_an_integer_in_exact_numbers() -> None:
    assert _run("truncated", Fraction(7, 2)) == 3


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (math.inf, [True, True]),
        (-math.inf, [False, False]),
        (math.nan, [False, False]),
    ],
)
def test_a_rational_compares_with_a_nonfinite_float(
    other: float, expected: list[bool]
) -> None:
    value = RationalTensor([Fraction(1, 3), Fraction(-5)])
    assert (value < other).tolist() == expected
    assert (value != other).tolist() == [True, True]
    assert torch.isfinite(value).tolist() == [True, True]


def test_a_tensor_with_infinite_and_integral_entries_compares_exactly() -> None:
    value = RationalTensor([Fraction(1, 3), Fraction(4)])
    bounds = torch.tensor([math.inf, 4.0], dtype=torch.float64)
    assert (value < bounds).tolist() == [True, False]


def test_a_finite_float_that_is_not_an_integer_is_still_refused() -> None:
    with pytest.raises(InexactOperation, match="carries rounding"):
        _ = RationalTensor([Fraction(1, 3)]) < 0.5
