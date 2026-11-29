"""Distinguish a proved stable equality from equal values at one point."""

from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactGradient,
    ExactJvp,
    ExactMixedDerivative,
    JvpBoundaryError,
    JvpUnsupported,
    dumps,
    exact_gradient,
    exact_jvp,
    exact_mixed_derivative,
    loads,
)

_SOURCE = """\
define stable(x : Real) : Real !{} =
    if x * x > x * x then
        return x / 0.0
    else
        return x * x * x

define stable_true(x : Real) : Real !{} =
    if x <= x then
        return x * x * x
    else
        return x / 0.0

define boundary(x : Real) : Real !{} =
    if x > 2.0 then
        return x
    else
        return 3.0 * x

define undefined(x : Real) : Real !{} =
    if 1.0 / x == 1.0 / x then
        return x * x
    else
        return 0.0
"""


@pytest.fixture(scope="module")
def module():
    compiled = Compiler(parse(_SOURCE), module_name="stable-equality").qiec_module
    assert compiled is not None
    return loads(dumps(compiled))


@pytest.mark.parametrize("name", ("stable", "stable_true"))
@pytest.mark.parametrize("point", (Fraction(-1, 2), Fraction(0), Fraction(2)))
def test_identical_checked_real_operands_have_one_regular_branch(module, name, point):
    assert exact_jvp(module, name, (point,), (2,)) == ExactJvp(point**3, 6 * point**2)
    assert exact_gradient(module, name, (point,)) == ExactGradient(
        point**3, (3 * point**2,)
    )
    assert exact_mixed_derivative(
        module, name, (point,), (2,), (-3,)
    ) == ExactMixedDerivative(point**3, 6 * point**2, -9 * point**2, -36 * point)


def test_equal_but_distinct_operands_do_not_prove_a_regular_branch(module):
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        exact_jvp(module, "boundary", (2,), (0,))
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        exact_gradient(module, "boundary", (2,))


def test_identical_comparison_does_not_erase_reached_partial_operands(module):
    assert exact_jvp(module, "undefined", (2,), (3,)) == ExactJvp(4, 12)
    with pytest.raises(JvpUnsupported, match="denominator|division"):
        exact_jvp(module, "undefined", (0,), (3,))
