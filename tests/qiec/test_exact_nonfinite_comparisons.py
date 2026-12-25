"""Exact runs compare rationals with infinities and NaN, as `isfinite` does.

`torch.isfinite` of a tensor decomposes into a comparison with an infinite
float, and a rational compares with an infinity or a NaN exactly. So the
primitives that validate their operands with it, `positive_parameter` and
`real_to_int`, run in exact numbers, and still refuse the values they
refuse in floating ones. A finite float that is not an integer is still
refused as an operand, and so is a NaN anywhere but in a
comparison.
"""

from __future__ import annotations

import math
from collections.abc import Callable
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


@pytest.mark.parametrize("other", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize(
    "operation",
    [
        lambda value, other: value + other,
        lambda value, other: torch.minimum(value, other),
        lambda value, other: torch.stack([value, other]),
        lambda value, other: torch.where(value < 0, value, other),
    ],
    ids=["add", "minimum", "stack", "where"],
)
def test_only_nan_is_refused_as_a_nonfinite_operand(
    operation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], other: float
) -> None:
    # No integer is infinite or NaN, and the int64 cast of an infinity is
    # the machine's choice, so reading one as an integer would make the
    # value of an exact run depend on the processor.
    value = RationalTensor([Fraction(1, 3), Fraction(4)])
    bounds = torch.tensor([other, 4.0], dtype=torch.float64)
    if math.isnan(other):
        with pytest.raises(InexactOperation, match="NaN"):
            operation(value, bounds)
    else:
        result = operation(value, bounds)
        assert isinstance(result, RationalTensor)
        expected = operation(torch.tensor([1 / 3, 4], dtype=torch.float64), bounds)
        assert torch.equal(torch.tensor(result.exact(), dtype=torch.float64), expected)


def test_the_endpoints_preserve_exact_fractions_and_order():
    large = Fraction(10**430, 3)
    row = RationalTensor([-math.inf, large, math.inf])
    assert row.exact() == (-math.inf, large, math.inf)
    assert torch.isinf(row).tolist() == [True, False, True]
    assert torch.isfinite(row).tolist() == [False, True, False]
    assert torch.isposinf(row).tolist() == [False, False, True]
    assert torch.isneginf(row).tolist() == [True, False, False]
    assert (row + RationalTensor(large)).exact() == (-math.inf, 2 * large, math.inf)
    assert torch.sort(-row).values.exact() == (-math.inf, -large, math.inf)
    assert (RationalTensor(large) / row).exact() == (0, 1, 0)
    assert (row * -2).exact() == (math.inf, -2 * large, -math.inf)
    assert (row / -2).exact() == (math.inf, -large / 2, -math.inf)
    assert torch.floor(row).exact() == (-math.inf, large // 1, math.inf)
    assert torch.round(row).exact() == (-math.inf, round(large), math.inf)


@pytest.mark.parametrize(
    "operation",
    [
        lambda x: x - x,
        lambda x: x + (-x),
        lambda x: x * 0,
        lambda x: x / x,
        lambda x: x % 2,
        lambda x: 1 % x,
        lambda x: x.to(torch.int64),
        lambda x: x.frac(),
        lambda x: x.sum(),
    ],
)
def test_no_indeterminate_form_returns_an_exact_value(operation):
    with pytest.raises(InexactOperation):
        operation(RationalTensor([math.inf, -math.inf]))


def test_exact_powers_at_the_endpoints():
    x = RationalTensor([-math.inf, math.inf])
    assert (x**2).exact() == (math.inf, math.inf)
    assert (x**3).exact() == (-math.inf, math.inf)
    assert (x**0).exact() == (1, 1)
    assert (x**-1).exact() == (0, 0)
    assert (RationalTensor(2) ** x).exact() == (0, math.inf)
    with pytest.raises(InexactOperation):
        _ = RationalTensor(1) ** x
