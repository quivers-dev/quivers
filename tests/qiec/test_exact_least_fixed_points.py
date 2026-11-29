"""Least-point sensitivities against an independent nonlinear branch oracle."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as Q

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ComputationId,
    ImplicitRootError,
    JvpLimit,
    JvpUnsupported,
    dumps,
    exact_gradient,
    exact_implicit_gradient,
    exact_least_fixed_point_gradient,
    loads,
)
from quivers.transpile import transpile

_SOURCE = """
define quadratic(y : Real, a : Real, c : Real) : Real !{} =
    return a * y * y + c

define first(x : Real, y : Real, a : Real, c : Real, d : Real) : Real !{} =
    quadratic(y, a, c)

define second(x : Real, y : Real, a : Real, c : Real, d : Real) : Real !{} =
    return 0.5 * x + d

define reduced(y : Real, a : Real, c : Real, d : Real) : Real !{} =
    return y - (a * y * y + c) / 2.0 - d
"""
_STATE = Q(3, 2), Q(1)


def _compiled(source=_SOURCE):
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    names = {item.name: item.id for item in module.computations}
    return module, (names["first"], names["second"])


def _point(epsilon):
    return 1 - epsilon, Q(1, 2) + epsilon, Q(1, 4)


def _branch(a, c, d):
    # Eliminate x in y = x/2 + d. The smaller branch is the one
    # continuous with the finite affine solution as a goes to zero.
    discriminant = 1 - 2 * a * (c / 2 + d)
    root = (1 - discriminant.sqrt()) / a
    return 2 * (root - d), root


@pytest.mark.parametrize("epsilon", (Q(1, 8), Q(1, 2**64)))
def test_authored_least_fixed_point_jacobian_matches_closed_branch(epsilon):
    module, ids = _compiled()
    a, c, d = _point(epsilon)
    result = exact_least_fixed_point_gradient(
        module, ids, _STATE, (a, c, d), (2 - epsilon, 1)
    )
    assert result.components == ids and result.arguments == (a, c, d)
    assert result.state == _STATE
    assert result.state_jacobian == ((0, 2 * a), (Q(1, 2), 0))
    assert result.spectral_bound == 1 - epsilon / 2
    assert result.semantics.kind == "implicit"
    assert {condition.name for condition in result.semantics.implicit_conditions} == {
        "positive-least-fixed-point",
        "spectral-radius-below-one",
    }
    assert result.gradient == (
        (1 / epsilon, 1 / epsilon, 2 * a / epsilon),
        (1 / (2 * epsilon), 1 / (2 * epsilon), 1 / epsilon),
    )
    restored = exact_least_fixed_point_gradient(
        loads(dumps(module)), ids, _STATE, (a, c, d), (2 - epsilon, 1)
    )
    # The source term objects may share references differently after decoding.
    assert replace(restored, work=result.work) == result
    assert (
        exact_least_fixed_point_gradient(
            module, ids, _STATE, (a, c, d), (2 - epsilon, 1), max_work=result.work
        )
        == result
    )
    with localcontext() as context:
        context.prec = 200
        point = tuple(Decimal(q.numerator) / Decimal(q.denominator) for q in (a, c, d))
        assert _branch(*point) == _STATE
        step = Decimal(2) ** -260
        for column in range(3):
            lo, hi = (
                _branch(*(v + sign * step * (i == column) for i, v in enumerate(point)))
                for sign in (-1, 1)
            )
            for row, (upper, lower) in enumerate(zip(hi, lo, strict=True)):
                observed = (upper - lower) / (2 * step)
                primal = result.gradient[row][column]
                expected = Decimal(primal.numerator) / Decimal(primal.denominator)
                assert abs(observed / expected - 1) < Decimal(2) ** -245
    with pytest.raises(JvpLimit, match="work limit"):
        exact_least_fixed_point_gradient(
            module,
            ids,
            _STATE,
            (a, c, d),
            (2 - epsilon, 1),
            max_work=result.work - 1,
        )


def test_exact_larger_positive_root_and_critical_endpoint_refuse():
    module, ids = _compiled()
    epsilon = Q(1, 2**64)
    a, c, d = _point(epsilon)
    y = (1 + epsilon) / a
    x = 2 * (y - d)
    assert x > _STATE[0] and y > _STATE[1]
    assert exact_gradient(module, "first", (x, y, a, c, d)).value == x
    assert exact_gradient(module, "second", (x, y, a, c, d)).value == y
    # A generic residual certifier legitimately distinguishes both regular roots.
    assert (
        exact_implicit_gradient(module, "reduced", y, (a, c, d)).state_derivative
        == -epsilon
    )
    with pytest.raises(ImplicitRootError, match="strictly contract"):
        exact_least_fixed_point_gradient(
            module, ids, (x, y), (a, c, d), (2 - epsilon, 1)
        )
    critical = _point(Q(0))
    assert exact_gradient(module, "first", (*_STATE, *critical)).value == _STATE[0]
    assert exact_gradient(module, "second", (*_STATE, *critical)).value == _STATE[1]
    with pytest.raises(ImplicitRootError, match="strictly contract"):
        exact_least_fixed_point_gradient(module, ids, _STATE, critical, (2, 1))
    # Increasing c at criticality makes the exact discriminant negative.
    a, c, d = critical
    assert 1 - 2 * a * ((c + epsilon) / 2 + d) == -epsilon


def test_same_primal_and_same_state_jacobian_do_not_fix_parameter_sensitivity():
    module, ids = _compiled()
    mutant, mutant_ids = _compiled(_SOURCE.replace("0.5 * x + d", "0.5 * x + 0.25"))
    assert mutant_ids == ids
    epsilon = Q(1, 8)
    point, witness = _point(epsilon), (2 - epsilon, 1)
    original = exact_least_fixed_point_gradient(module, ids, _STATE, point, witness)
    changed = exact_least_fixed_point_gradient(mutant, ids, _STATE, point, witness)
    assert changed.state == original.state
    assert changed.state_jacobian == original.state_jacobian
    assert changed.spectral_bound == original.spectral_bound
    assert changed.gradient == tuple((*row[:2], 0) for row in original.gradient)
    assert tuple(row[2] for row in original.gradient) == (14, 8)


def test_structural_zero_and_pointwise_zero_have_distinct_neighborhood_contracts():
    point, witness = _point(Q(1, 8)), (Q(15, 8), 1)
    module, ids = _compiled()
    initial = exact_least_fixed_point_gradient(module, ids, _STATE, point, witness)
    zero, _ = _compiled(
        _SOURCE.replace(
            "    quadratic(y, a, c)",
            "    let value <- quadratic(y, a, c)\n    return value + (a - a) * x",
        )
    )
    checked = exact_least_fixed_point_gradient(zero, ids, _STATE, point, witness)
    assert checked.gradient == initial.gradient
    for additional in (
        "(d - 0.25) * (x - 1.5)",
        "-0.125 * (x - 1.5)",
    ):
        changed, _ = _compiled(
            _SOURCE.replace(
                "    quadratic(y, a, c)",
                f"    let value <- quadratic(y, a, c)\n    return value + {additional}",
            )
        )
        assert exact_gradient(changed, "first", (*_STATE, *point)).value == _STATE[0]
        with pytest.raises(
            JvpUnsupported, match="positive or identically zero coefficients"
        ):
            exact_least_fixed_point_gradient(changed, ids, _STATE, point, witness)


def test_scalar_singleton_and_empty_parameter_jacobian():
    source = "define constant(x : Real) : Real !{} =\n    return 2.0\n"
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    result = exact_least_fixed_point_gradient(
        module, (module.computations[0].id,), (2,), (), (1,)
    )
    assert result.state == (2,) and result.gradient == ((),)
    assert result.state_jacobian == ((0,),) and result.spectral_bound == 0


def test_three_coupled_coordinates_preserve_independent_state_order():
    source = """
define one(x : Real, y : Real, z : Real, p : Real) : Real !{} =
    return (y * y) / 16.0 + 1.0625 + p

define two(x : Real, y : Real, z : Real, p : Real) : Real !{} =
    return z / 4.0 + 2.0

define three(x : Real, y : Real, z : Real, p : Real) : Real !{} =
    return x / 8.0 + 3.75
"""
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    names = {item.name: item.id for item in module.computations}
    result = exact_least_fixed_point_gradient(
        module,
        tuple(names[name] for name in ("one", "two", "three")),
        (2, 3, 4),
        (Q(3, 8),),
        (1, 1, 1),
    )
    assert result.spectral_bound == Q(3, 8)
    # Eliminating y and z gives dx = 1 + (3 / 256) dx.
    assert result.gradient == ((Q(256, 253),), (Q(8, 253),), (Q(32, 253),))


def test_actual_emitted_components_and_independent_torch_derivatives():
    pytest.importorskip("pyro")
    module, ids = _compiled()
    epsilon = Q(1, 8)
    point = _point(epsilon)
    result = exact_least_fixed_point_gradient(
        module, ids, _STATE, point, (2 - epsilon, 1)
    )
    inputs = tuple(
        torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
        for value in (*_STATE, *point)
    )
    namespace = {}
    exec(transpile(parse(_SOURCE), target="pyro"), namespace)
    emitted = tuple(namespace[f"qiec_{name}"](*inputs) for name in ("first", "second"))
    assert tuple(value.item() for value in emitted) == _STATE
    rows = tuple(
        torch.autograd.grad(value, inputs, materialize_grads=True) for value in emitted
    )
    a, c, d = inputs[2:]
    # Independent differentiation of the explicit smaller quadratic root.
    y = (1 - torch.sqrt(1 - 2 * a * (c / 2 + d))) / a
    x = 2 * (y - d)
    derivatives = tuple(
        tuple(
            value.item()
            for value in torch.autograd.grad(coordinate, inputs[2:], retain_graph=True)
        )
        for coordinate in (x, y)
    )
    for i, reference in enumerate(derivatives):
        assert tuple(float(value) for value in result.gradient[i]) == pytest.approx(
            reference, abs=1e-13
        )
        native_row = result.state_jacobian[i]
        assert tuple(value.item() for value in rows[i][:2]) == native_row
        # The emitted map has derivative J D + G, equal to D.
        for j in range(3):
            dj = sum(
                (
                    coefficient * result.gradient[k][j]
                    for k, coefficient in enumerate(native_row)
                ),
                rows[i][2 + j].item(),
            )
            assert dj == result.gradient[i][j]


def test_shape_wrong_point_partial_and_budget_failures_have_clear_boundaries():
    module, ids = _compiled()
    point, witness = _point(Q(1, 8)), (Q(15, 8), 1)
    with pytest.raises(ValueError, match="dimensions"):
        exact_least_fixed_point_gradient(module, ids, _STATE, point, (1,))
    with pytest.raises(ValueError, match="positional signature"):
        exact_least_fixed_point_gradient(
            module, (*ids[:1], ComputationId.derive("other")), _STATE, point, witness
        )
    with pytest.raises(ImplicitRootError, match="must be positive"):
        exact_least_fixed_point_gradient(module, ids, _STATE, point, (1, 0))
    with pytest.raises(ImplicitRootError, match="does not fix"):
        exact_least_fixed_point_gradient(module, ids, (2, 1), point, witness)
    with pytest.raises(JvpLimit, match="work limit"):
        exact_least_fixed_point_gradient(
            module, ids, _STATE, point, witness, max_work=1
        )
    with pytest.raises(JvpLimit, match="steps"):
        exact_least_fixed_point_gradient(module, ids, _STATE, point, witness, fuel=1)
    denominator, _ = _compiled(
        _SOURCE.replace("    return a * y * y + c", "    return (a * y * y + c) / y")
    )
    with pytest.raises(JvpUnsupported, match="constant divisor"):
        exact_least_fixed_point_gradient(denominator, ids, _STATE, point, witness)
