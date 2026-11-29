"""Exact second actions of an actually lowered nominal forward guard."""

from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExecutionFailure,
    ForwardDiffInstance,
    JvpBoundaryError,
    discharge_module,
    dumps,
    elaborate_forward_diff,
    exact_gradient,
    exact_jvp,
    exact_mixed_derivative,
    loads,
    run_named,
)
from quivers.qiec.numbers import host_value
from quivers.transpile._entry import _emit_target
from quivers.transpile.ir import IRProgram
from quivers.transpile.qiec_ir import project_for_target

_SOURCE = """
family Number : Type
    constructor Coefficients : Real * Real -> Number

effect Forward
    seed : Real * Real -> Number
    add : Number * Number -> Number
    mul : Number * Number -> Number
    less : Number * Number -> Bool
    stop_primal : Number -> Real
    stop_tangent : Number -> Real

instance f : Forward

handler directional for Forward : Real -> Real [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    less resumes 1
    stop_primal resumes 1
    stop_tangent resumes 1

define derivative(x : Real, d : Real) : Real !{} =
    handle f with directional in
        let input <- perform f.seed(x, d)
        let cut <- perform f.seed(1.0, 0.0)
        let below <- perform f.less(input, cut)
        if below then
            let squared <- perform f.mul(input, input)
            let cubed <- perform f.mul(squared, input)
            perform f.stop_tangent(cubed)
        else
            let doubled <- perform f.add(input, input)
            let output <- perform f.mul(doubled, doubled)
            perform f.stop_tangent(output)
"""


def _compile(source=_SOURCE):
    module = Compiler(parse(source), module_name="exact-nominal-guard").qiec_module
    assert module is not None
    (instance,) = module.instances
    (handler,) = module.handlers
    (constructor,) = module.constructors
    spec = ForwardDiffInstance(instance.entry.instance, handler.id, constructor.id)
    return elaborate_forward_diff(module, (spec,))


def _emit(module):
    discharged = discharge_module(module)
    assert not discharged.obstacles
    projected = project_for_target(module, discharged, "pyro")
    ir = IRProgram(name=projected.module, inputs=(), body=(), module=projected)
    namespace = {}
    exec(_emit_target(ir, "pyro"), namespace)
    return namespace["qiec_derivative"]


_BOUNDARY = "qiec-forward-comparison-boundary"
_U = (2, -1)
_V = (1, 3)
_UPPER = """            let doubled <- perform f.add(input, input)
            let output <- perform f.mul(doubled, doubled)
            perform f.stop_tangent(output)"""


def _native(module, point):
    arguments = tuple(float(value) for value in point)
    return host_value(run_named(module, "derivative", arguments).value)


def _emitted_gradient(module, point):
    arguments = tuple(
        torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in point
    )
    value = _emit(module)(*arguments)
    gradient = torch.autograd.grad(value, arguments)
    return value.item(), tuple(item.item() for item in gradient)


@pytest.mark.parametrize(("x", "d"), ((-2, 3), (2, 3), (Fraction(1, 2), -4)))
def test_exact_reverse_over_nominal_forward_matches_analytic_and_emitted_actions(x, d):
    # The authored preceding forward handler computes d * f'(x).
    if x < 1:
        expected = 3 * x**2 * d
        gradient = (6 * x * d, 3 * x**2)
        mixed = 12 * d + 30 * x
    else:
        expected = 8 * x * d
        gradient = (8 * d, 8 * x)
        mixed = 40
    first = sum(a * b for a, b in zip(gradient, _U, strict=True))
    second = sum(a * b for a, b in zip(gradient, _V, strict=True))

    named = _compile()
    discharged = discharge_module(named)
    assert not discharged.obstacles
    artifacts = (named, discharged.module, loads(dumps(named)))
    for artifact in artifacts:
        point = (x, d)
        result = exact_gradient(artifact, "derivative", point)
        assert (result.value, result.gradient) == (expected, gradient)
        jvp = exact_jvp(artifact, "derivative", point, _U)
        assert (jvp.value, jvp.tangent) == (expected, first)
        second_action = exact_mixed_derivative(artifact, "derivative", point, _U, _V)
        assert (
            second_action.value,
            second_action.first,
            second_action.second,
            second_action.mixed,
        ) == (expected, first, second, mixed)
        assert _native(artifact, point) == expected
    assert _emitted_gradient(named, (x, d)) == (expected, gradient)


def test_same_first_action_can_have_a_different_second_derivative():
    quartic = _SOURCE.replace(
        _UPPER,
        """            let half <- perform f.seed(0.5, 0.0)
            let squared <- perform f.mul(input, input)
            let quartic <- perform f.mul(squared, squared)
            let output <- perform f.mul(half, quartic)
            perform f.stop_tangent(output)""",
    )
    original, mutant = _compile(), _compile(quartic)
    point = (2, 1)
    for source, wanted in ((original, (8, 16)), (mutant, (24, 16))):
        exact = exact_gradient(source, "derivative", point)
        assert (exact.value, exact.gradient) == (16, wanted)
        assert _emitted_gradient(source, point) == (16, wanted)


@pytest.mark.parametrize(
    ("source", "point"),
    (
        (_SOURCE, (1, 0)),
        (_SOURCE.replace("f.less(input, cut)", "f.less(cut, cut)"), (2, 3)),
    ),
)
def test_strict_comparison_refuses_reached_equality_even_for_constant_operands(
    source, point
):
    named = _compile(source)
    discharged = discharge_module(named)
    assert not discharged.obstacles
    for artifact in (named, discharged.module):
        with pytest.raises(JvpBoundaryError, match=_BOUNDARY):
            exact_jvp(artifact, "derivative", point, (0, 0))
        with pytest.raises(JvpBoundaryError, match=_BOUNDARY):
            exact_gradient(artifact, "derivative", point)
        with pytest.raises(ExecutionFailure, match=_BOUNDARY):
            _native(artifact, point)
    with pytest.raises(ValueError, match=_BOUNDARY):
        _emit(named)(*point)


def test_unexecuted_diagonal_strict_comparison_stays_lazy():
    nested = _SOURCE.replace(
        _UPPER,
        """            let diagonal <- perform f.less(cut, cut)
            if diagonal then
                perform f.stop_tangent(cut)
            else
                perform f.stop_tangent(input)""",
    )
    named = _compile(nested)
    discharged = discharge_module(named)
    assert not discharged.obstacles
    for artifact in (named, discharged.module):
        accepted = exact_gradient(artifact, "derivative", (-2, 3))
        assert (accepted.value, accepted.gradient) == (36, (-36, 12))
        with pytest.raises(JvpBoundaryError, match=_BOUNDARY):
            exact_gradient(artifact, "derivative", (2, 3))
    assert _emitted_gradient(named, (-2, 3)) == (36, (-36, 12))
    with pytest.raises(ValueError, match=_BOUNDARY):
        _emit(named)(2, 3)


def test_rational_adapter_preserves_ordinary_constant_comparison():
    source = """
define direct(x : Real) : Real !{} =
    if 1.0 < 1.0 then
        return 13.0
    else
        return x * x
"""
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    result = exact_gradient(module, "direct", (2,))
    assert (result.value, result.gradient) == (4, (4,))
