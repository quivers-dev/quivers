"""Exact first derivatives through locally stable scalar interval branches."""

from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    ExactGradient,
    ExactJvp,
    JvpBoundaryError,
    KernelError,
    dumps,
    exact_gradient,
    exact_jvp,
    loads,
    run_named,
)


_SOURCE = """\
effect Rail
    step : Real -> Real

instance rail : Rail

handler bounded for Rail : Real -> Real [coverage=total]
    step(x : Real) resumes [1, 2] =>
        let first <- resume(x + 1.0)
        if x > 0.0 then
            let second <- resume(2.0 * x)
            return 2.0 * first - second
        else
            return 3.0 * first

define piece(x : Real, y : Real) : Real !{} =
    handle rail with bounded in
        let z <- perform rail.step(x)
        return z * z + x * y
"""
_DIRECTION = (Fraction(2, 5), Fraction(-3, 7))


def _compiled(source=_SOURCE):
    return Compiler(parse(source), module_name="real_interval").qiec_module


@pytest.fixture(scope="module")
def module():
    wire = dumps(_compiled())
    restored = loads(wire)
    assert dumps(restored) == wire
    return restored


@pytest.mark.parametrize(
    ("x", "value", "gradient", "tangent", "shots"),
    [
        (
            Fraction(3, 2),
            Fraction(9, 2),
            (Fraction(-4, 3), Fraction(3, 2)),
            Fraction(-247, 210),
            (0, 1),
        ),
        (
            Fraction(-3, 2),
            Fraction(-9, 4),
            (Fraction(-1), Fraction(-9, 2)),
            Fraction(107, 70),
            (0,),
        ),
    ],
)
def test_real_interval_derivatives_match_the_two_polynomial_branches(
    module, x, value, gradient, tangent, shots
):
    # The first and second shots evaluate (x+1)^2+xy and 4x^2+xy.
    # The two branches simplify to -2x^2+4x+2+xy and 3x^2+6x+3+3xy.
    point = (x, Fraction(2, 3))
    assert exact_jvp(module, "piece", point, _DIRECTION) == ExactJvp(value, tangent)
    assert exact_gradient(module, "piece", point) == ExactGradient(value, gradient)

    arguments = tuple(
        torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
        for value in point
    )
    result = run_named(module, "piece", arguments)
    assert float(result.value.detach()) == pytest.approx(float(value), rel=1e-13)
    assert tuple(float(g) for g in torch.autograd.grad(result.value, arguments)) == (
        pytest.approx(tuple(float(g) for g in gradient), rel=1e-13)
    )
    assert (
        tuple(
            event.detail["shot"]
            for event in result.trace
            if event.event == "resumption.invoked"
        )
        == shots
    )
    assert sum(event.event == "clause.answered" for event in result.trace) == 1


def test_a_zero_primal_shot_retains_its_derivative(module):
    point = (1, -4)
    assert exact_jvp(module, "piece", point, _DIRECTION) == ExactJvp(
        Fraction(0), Fraction(-71, 35)
    )
    assert exact_gradient(module, "piece", point) == ExactGradient(
        Fraction(0), (Fraction(-4), Fraction(1))
    )
    # Both shots still run and both return zero at this point. Dropping
    # the contribution of the second answer changes only the derivative.
    dropped = _compiled(_SOURCE.replace("2.0 * first - second", "2.0 * first"))
    assert exact_gradient(dropped, "piece", point) == ExactGradient(
        Fraction(0), (Fraction(0), Fraction(2))
    )


def test_a_zero_direction_cannot_certify_an_interval_branch_boundary(module):
    point = (0, Fraction(2, 3))
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        exact_jvp(module, "piece", point, (0, 0))
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        exact_gradient(module, "piece", point)


@pytest.mark.parametrize(
    ("original", "altered", "message"),
    [
        (
            "3.0 * first",
            "exp(first)",
            "transparent control, found PrimitiveApplication",
        ),
        ("3.0 * first", "1.0e400 * first", "needs finite Real literals"),
        (
            "        return z * z + x * y",
            "        let again <- perform rail.step(z)\n        return again * again + x * y",
            "transparent control, found Perform",
        ),
    ],
)
def test_real_scope_refuses_unsupported_values_or_additional_requests(
    original, altered, message
):
    with pytest.raises(KernelError, match=message):
        _compiled(_SOURCE.replace(original, altered))


def test_real_values_do_not_relax_the_lexical_bounds():
    with pytest.raises(QiecDiagnosticError, match=r"lexical use \[1,2\].*\[2,2\]"):
        _compiled(_SOURCE.replace("resumes [1, 2]", "resumes [2, 2]"))
