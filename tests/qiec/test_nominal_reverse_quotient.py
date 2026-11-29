"""Strict nominal quotient in the named and flat reverse sweeps."""

from __future__ import annotations

from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ExecutionFailure,
    KernelError,
    QiecModule,
    compile_reverse_diff,
    discharge_module,
    elaborate_reverse_diff,
    exact_gradient,
    run_named,
    validate_module,
)
from quivers.qiec import reverse_diff
from quivers.qiec.numbers import host_value
from quivers.qiec.serialization import dumps, loads
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import _emit_target
from quivers.transpile.ir import IRProgram
from quivers.transpile.qiec_ir import project_for_target

_SOURCE = """\
family ReverseReal : Type
    constructor Vertex : Real * Int -> ReverseReal

effect ReverseDiff
    seed : Int * Real -> ReverseReal
    add : Int * ReverseReal * ReverseReal -> ReverseReal
    mul : Int * ReverseReal * ReverseReal -> ReverseReal
    div : Int * ReverseReal * ReverseReal -> ReverseReal
    stop : ReverseReal -> ReverseReal

instance r : ReverseDiff
handler reverse for ReverseDiff : ReverseReal -> (Real * Real * Real * Real) [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    div resumes 1
    stop resumes 1

define quotient(x : Real, y : Real) : (Real * Real * Real * Real) !{} =
    handle r with reverse in
        let a <- perform r.seed(0, x)
        let b <- perform r.seed(1, y)
        let q <- perform r.div(2, a, b)
        perform r.stop(q)
"""
_CALLER = """\
define gated(active : Bool, x : Real, y : Real) : (Real * Real * Real * Real) !{} =
    if active then
        let result <- quotient(x, y)
        return result
    else
        return (7.0, 0.0, 0.0, 0.0)
"""
_DIVISION_DOMAIN = "qiec-forward-division-domain"
_DIVISION_RANGE = "qiec-forward-division-range"
_LOWERINGS = (elaborate_reverse_diff, compile_reverse_diff)


def _module(source: str = _SOURCE) -> QiecModule:
    module = Compiler(parse(source), module_name="reverse-quotient").qiec_module
    assert module is not None
    return module


def _lower(module, lowering):
    (instance,) = module.instances
    (handler,) = module.handlers
    (constructor,) = module.constructors
    return lowering(module, instance.entry.instance, handler.id, constructor.id)


def _native(module, point, name="quotient"):
    return host_value(run_named(module, name, point).value)


def _emitted(module, name="quotient", target="pyro"):
    discharged = discharge_module(module)
    assert not discharged.obstacles
    projected = project_for_target(module, discharged, target)
    ir = IRProgram(name=projected.module, inputs=(), body=(), module=projected)
    emitted = _emit_target(ir, target)
    namespace = {}
    exec(emitted, namespace)
    return namespace["qiec_" + name]


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_both_ordered_adjoint_edges_survive_wire_and_emission(lowering):
    reference = _module(
        "define direct(x : Real, y : Real) : Real !{} =\n    return x / y\n"
    )
    artifact = _lower(_module(), lowering)
    restored = loads(dumps(artifact))
    assert isinstance(restored, QiecModule) and restored == artifact
    emitted = _emitted(restored)
    for x, y in ((3, 2), (3, -2), (0, 4), (-2, 1)):
        # Independent rational quotient rule, without generated vertices.
        value = Fraction(x, y)
        adjoints = Fraction(1, y), Fraction(-x, y * y)
        reference_result = exact_gradient(reference, "direct", (x, y))
        assert (reference_result.value, reference_result.gradient) == (value, adjoints)
        expected = (value, *adjoints, 1)
        assert _native(restored, (x, y)) == emitted(x, y) == expected

    with pytest.raises(UnsupportedConstruct) as refusal:
        _emitted(restored, target="stan")
    assert "qiec:capability:strict-scalar-division:quotient" in refusal.value.kinds


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_repeated_predecessor_receives_both_contributions(lowering):
    source = _SOURCE.replace("div(2, a, b)", "div(2, a, a)")
    artifact = _lower(_module(source), lowering)
    # Along the shared scalar direction x/x is identically 1 near x=2.
    assert _native(artifact, (2.0, 3.0)) == _emitted(artifact)(2.0, 3.0) == (1, 0, 0, 1)


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_quotient_accumulates_nonunit_cotangent_from_two_later_edges(lowering):
    source = _SOURCE.replace(
        "(Real * Real * Real * Real)", "(Real * Real * Real * Real * Real)"
    ).replace(
        "        perform r.stop(q)",
        "        let squared <- perform r.mul(3, q, q)\n"
        "        perform r.stop(squared)",
    )
    artifact = _lower(_module(source), lowering)
    # For f=(x/y)^2, df/dx=2x/y^2 and df/dy=-2x^2/y^3.
    expected = (Fraction(9, 4), Fraction(3, 2), Fraction(-9, 4), 3, 1)
    assert _native(artifact, (3.0, 2.0)) == _emitted(artifact)(3.0, 2.0) == expected


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_reached_partial_primal_is_strict_even_with_zero_cotangent(lowering):
    source = _SOURCE.replace("stop(q)", "stop(a)")
    artifact = _lower(_module(source), lowering)
    emitted = _emitted(artifact)
    assert _native(artifact, (3.0, 2.0)) == emitted(3.0, 2.0) == (3, 1, 0, 0)
    for divisor in (0.0, -0.0, float("inf")):
        with pytest.raises(ExecutionFailure, match=_DIVISION_DOMAIN):
            _native(artifact, (3.0, divisor))
        with pytest.raises(ValueError, match=_DIVISION_DOMAIN):
            emitted(3.0, divisor)


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_finite_primal_does_not_mask_nonfinite_quotient_adjoint(lowering):
    artifact = _lower(_module(), lowering)
    # q and 1/y are finite in binary64. The denominator contribution
    # -1/y^2 is outside its range.
    with pytest.raises(ExecutionFailure, match=_DIVISION_RANGE):
        _native(artifact, (1.0, 1e-300))
    with pytest.raises(ValueError, match=_DIVISION_RANGE):
        _emitted(artifact)(1.0, 1e-300)


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_skipped_ordinary_call_does_not_evaluate_its_partial_divisor(lowering):
    module = _module(_SOURCE + _CALLER)
    owners = {entry.name: entry for entry in module.computations}
    selected = module.with_(computations=(owners["quotient"],), entries=())
    lowered = _lower(selected, lowering)
    artifact = lowered.with_(computations=(*lowered.computations, owners["gated"]))
    validate_module(artifact)
    emitted = _emitted(artifact, "gated")
    assert (
        _native(artifact, (False, 3.0, 0.0), "gated")
        == emitted(False, 3.0, 0.0)
        == (
            7,
            0,
            0,
            0,
        )
    )
    with pytest.raises(ExecutionFailure, match=_DIVISION_DOMAIN):
        _native(artifact, (True, 3.0, 0.0), "gated")
    with pytest.raises(ValueError, match=_DIVISION_DOMAIN):
        emitted(True, 3.0, 0.0)


@pytest.mark.parametrize("lowering", _LOWERINGS)
def test_nominal_quotient_requires_the_same_grade_one_signature(lowering):
    module = _module(_SOURCE.replace("div resumes 1", "div resumes omega"))
    validate_module(module)
    with pytest.raises(KernelError, match="total linear handler signature"):
        _lower(module, lowering)


def test_actual_emitted_wrong_denominator_sign_preserves_primal_and_fails_oracle(
    monkeypatch,
):
    source = _module()
    scalar = reverse_diff._scalar_operation

    def lose_sign(name, origin, *arguments):
        if name == "neg_real":
            return arguments[0]
        return scalar(name, origin, *arguments)

    monkeypatch.setattr(reverse_diff, "_scalar_operation", lose_sign)
    artifact = _lower(source, compile_reverse_diff)
    mutant = _emitted(artifact)(3.0, 2.0)
    expected = (Fraction(3, 2), Fraction(1, 2), Fraction(-3, 4), 1)
    assert mutant == _native(artifact, (3, 2)) == (1.5, 0.5, 0.75, 1)
    assert mutant[:2] == expected[:2] and mutant[2] != expected[2]
