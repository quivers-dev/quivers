"""Regular derivatives when a handled state update determines when to stop."""

from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExactGradient,
    ExactJvp,
    JvpBoundaryError,
    exact_gradient,
    exact_jvp,
    run_named,
    specialize_recursive_state,
)


_SOURCE = """\
effect Meter
    advance : Real -> Real
    halt : Real -> Real

instance meter : Meter

handler growth for Meter : Real -> Real with (state : Real) [coverage=total]
    advance(rate : Real) resumes 1 =>
        let updated = state * rate
        resume(updated) with (updated)
    halt(last : Real) resumes 0 =>
        return state * last + 3.0 * last

define seek(rate : Real, limit : Real) : Real !{meter} =
    let current <- perform meter.advance(rate)
    if current > limit then
        perform meter.halt(current)
    else
        let pending <- seek(rate, limit)
        return 7.0 * pending

define value(rate : Real, limit : Real, initial : Real) : Real !{} =
    handle meter with growth(initial) in
        seek(rate, limit)
"""
_NAME = "value"
_ZERO = (0, 0, 0)
_DIRECTION = (Fraction(1, 4), Fraction(-1, 8), Fraction(3, 16))
_AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_DEEP = (Fraction(2), Fraction(5, 2), Fraction(1, 2))
_NEAR = (Fraction(2), Fraction(3, 2), Fraction(1, 2))


def _compile(source=_SOURCE):
    return Compiler(parse(source), module_name="recursive-value-stop").qiec_module


@pytest.fixture(scope="module")
def owners():
    source = _compile()
    entry = next(item for item in source.computations if item.name == _NAME)
    return source, specialize_recursive_state(source, entry.id)


def _closed_form(point, depth):
    rate, _, initial = point
    state = initial * rate**depth
    return state**2 + 3 * state


def _check_open_stop_cell(point, depth):
    rate, limit, initial = point
    assert rate > 1 and initial > 0
    assert initial * rate ** (depth - 1) < limit < initial * rate**depth


def _nearby_derivative(owner, point, direction, depth):
    assert 1 <= depth <= 3
    step = Fraction(1, 2**12)

    def value_at(offset):
        shifted = tuple(
            x + offset * step * v for x, v in zip(point, direction, strict=True)
        )
        _check_open_stop_cell(shifted, depth)
        value = exact_jvp(owner, _NAME, shifted, _ZERO).value
        assert value == _closed_form(shifted, depth)
        return value

    # The central weights differentiate polynomials through degree eight
    # exactly. On the checked stop cell the answer along the line has
    # degree at most 2 * (depth + 1).
    weights = (Fraction(4, 5), Fraction(-1, 5), Fraction(4, 105), Fraction(-1, 280))
    return (
        sum(
            weight * (value_at(offset) - value_at(-offset))
            for offset, weight in enumerate(weights, start=1)
        )
        / step
    )


@pytest.mark.parametrize(
    ("point", "depth", "expected", "gradient", "tangent"),
    [
        (_DEEP, 3, 28, (66, 0, 88), Fraction(33)),
        (_NEAR, 2, 10, (14, 0, 28), Fraction(35, 4)),
    ],
)
def test_derivatives_follow_the_first_crossing_of_handled_state(
    owners, point, depth, expected, gradient, tangent
):
    source, _ = owners
    _check_open_stop_cell(point, depth)
    assert _closed_form(point, depth) == expected
    for graph in owners:
        assert exact_jvp(graph, _NAME, point, _DIRECTION) == ExactJvp(expected, tangent)
        assert exact_gradient(graph, _NAME, point) == ExactGradient(expected, gradient)
        assert _nearby_derivative(graph, point, _DIRECTION, depth) == tangent
        assert (
            tuple(_nearby_derivative(graph, point, axis, depth) for axis in _AXES)
            == gradient
        )

        args = tuple(
            torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
            for value in point
        )
        result = run_named(graph, _NAME, args)
        assert Fraction(result.value.detach().item()) == expected
        cotangents = torch.autograd.grad(result.value, args, allow_unused=True)
        assert (
            tuple(
                Fraction(item.item()) if item is not None else Fraction()
                for item in cotangents
            )
            == gradient
        )
        if graph is source:
            meter = next(item for item in source.effects if item.ref.name == "Meter")
            operations = {op.name: str(op.id) for op in meter.operations}
            requests = [
                event.detail["operation"]
                for event in result.trace
                if event.event == "operation.requested"
            ]
            assert requests == [operations["advance"]] * depth + [operations["halt"]]


def test_changed_stop_threshold_changes_value_and_gradient():
    altered = _compile(_SOURCE.replace("current > limit", "current > limit + 1.0"))
    wrong = exact_gradient(altered, _NAME, _NEAR)
    assert wrong == ExactGradient(28, (66, 0, 88))
    assert wrong != ExactGradient(10, (14, 0, 28))


def test_equality_at_the_actual_recursive_stop_refuses_even_a_zero_tangent(owners):
    point = (Fraction(2), Fraction(2), Fraction(1, 2))
    step = Fraction(1, 2**12)
    below = (point[0] - step, *point[1:])
    above = (point[0] + step, *point[1:])
    _check_open_stop_cell(below, 3)
    _check_open_stop_cell(above, 2)
    for graph in owners:
        from_below = exact_jvp(graph, _NAME, below, _ZERO).value
        from_above = exact_jvp(graph, _NAME, above, _ZERO).value
        assert from_below == _closed_form(below, 3)
        assert from_above == _closed_form(above, 2)
        assert from_below - from_above > 17
        assert float(run_named(graph, _NAME, tuple(map(float, point))).value) == 28.0
        with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
            exact_jvp(graph, _NAME, point, _ZERO)
        with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
            exact_gradient(graph, _NAME, point)
