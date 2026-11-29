"""Occurrence and partiality oracles for a checked ordered quotient fork."""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    ExecutionFailure,
    KernelError,
    QiecModule,
    compile_multishot_reverse_diff,
    discharge_module,
    exact_gradient,
    exact_jvp,
    run_named,
    validate_module,
)
from quivers.qiec import evaluator as machine
from quivers.qiec import reverse_diff
from quivers.qiec.numbers import host_value
from quivers.qiec.serialization import dumps, loads
from quivers.transpile import UnsupportedConstruct
from quivers.transpile._entry import _emit_target
from quivers.transpile.ir import IRProgram
from quivers.transpile.qiec_ir import project_for_target

_ANSWER = "(Real * Real * Real * Real * Real * Real * Real * Real * Real)"
_SOURCE = """
family ReverseReal : Type
    constructor Vertex : Real * Int -> ReverseReal

effect ReverseDiff
    seed : Int * Real -> ReverseReal
    add : Int * ReverseReal * ReverseReal -> ReverseReal
    mul : Int * ReverseReal * ReverseReal -> ReverseReal
    div : Int * ReverseReal * ReverseReal -> ReverseReal
    stop : ReverseReal -> ReverseReal

effect Choice
    fork : Unit -> Real

instance d : ReverseDiff
instance choice : Choice

handler divide_shots for Choice : ReverseReal -> ReverseReal [coverage=total, forwards=none, introduces=!{d}, implementation=authored]
    return z =>
        return z
    fork resumes omega =>
        let left <- resume(2.0)
        let right <- resume(6.0)
        let merged <- perform d.div(4, left, right)
        perform d.stop(merged)

handler reverse for ReverseDiff : ReverseReal -> ANSWER [coverage=total, forwards=none, implementation=foreign]
    seed resumes 1
    add resumes 1
    mul resumes 1
    div resumes 1
    stop resumes 1

define objective(x : Real) : ANSWER !{} =
    handle d with reverse in
        let x_vertex <- perform d.seed(0, x)
        handle choice with divide_shots in
            let shift <- perform choice.fork()
            let coefficient <- perform d.seed(1, shift)
            let denominator <- perform d.add(2, x_vertex, coefficient)
            let quotient <- perform d.div(3, x_vertex, denominator)
            return quotient
""".replace("ANSWER", _ANSWER)
_REFERENCE = """
effect Choice
    fork : Unit -> Real

instance choice : Choice

handler divide_shots for Choice : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return z =>
        return z
    fork resumes omega =>
        let left <- resume(2.0)
        let right <- resume(6.0)
        return left / right

define objective(x : Real) : Real !{} =
    handle choice with divide_shots in
        let shift <- perform choice.fork()
        return x / (x + shift)
"""


def _module(source: str = _SOURCE) -> QiecModule:
    module = Compiler(parse(source), module_name="multishot-quotient").qiec_module
    assert module is not None
    return module


def _compile(module: QiecModule) -> QiecModule:
    instance = next(
        item.entry.instance for item in module.instances if item.name == "d"
    )
    handler = next(item.id for item in module.handlers if item.name == "reverse")
    (constructor,) = module.constructors
    return compile_multishot_reverse_diff(module, instance, handler, constructor.id)


def _emitted(module, name="objective", target="pyro"):
    discharged = discharge_module(module)
    assert not discharged.obstacles
    projected = project_for_target(module, discharged, target)
    program = IRProgram(name=projected.module, inputs=(), body=(), module=projected)
    namespace = {}
    exec(_emit_target(program, target), namespace)
    return namespace["qiec_" + name]


def _analytic(point, second=6):
    x = Fraction(point)
    a, b = x + 2, x + second
    # Independent quotient after algebraic cancellation on the regular domain.
    # Perturbing a denominator or its private shift changes that denominator.
    return (
        b / a,
        (a - b) / a**2,
        -b / a**2,
        -b / a**2,
        b / x,
        1 / a,
        1 / a,
        -(b**2) / (a * x),
        1,
    )


def _value(module, point, name="objective"):
    return host_value(run_named(module, name, point).value)


def test_nominal_projection_matches_independent_choice_jvp_vjp_and_emitted_gradient():
    reference = _module(_REFERENCE)
    discharged = discharge_module(reference)
    assert not discharged.obstacles
    compiled = _compile(_module())
    restored = loads(dumps(compiled))
    assert isinstance(restored, QiecModule) and restored == compiled
    emitted = _emitted(restored)
    for x, direction in ((2, 3), (6, -2)):
        expected = _analytic(x)
        assert _value(reference, (x,)) == expected[0]
        for owner in (reference, discharged.module):
            vjp = exact_gradient(owner, "objective", (x,))
            jvp = exact_jvp(owner, "objective", (x,), (direction,))
            assert (vjp.value, *vjp.gradient) == expected[:2]
            assert (jvp.value, jvp.tangent) == (expected[0], expected[1] * direction)
        assert _value(restored, (x,)) == expected
        assert emitted(float(x)) == expected

    point = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    actual = emitted(point)
    direct = (point + 6) / (point + 2)
    (gradient,) = torch.autograd.grad(actual[0], point, retain_graph=True)
    (expected_gradient,) = torch.autograd.grad(direct, point, create_graph=True)
    assert (
        actual[1].item()
        == gradient.item()
        == expected_gradient.item()
        == Fraction(-1, 4)
    )
    (second,) = torch.autograd.grad(actual[1], point)
    (expected_second,) = torch.autograd.grad(expected_gradient, point)
    assert second.item() == expected_second.item() == Fraction(1, 8)

    with pytest.raises(UnsupportedConstruct) as refusal:
        _emitted(restored, target="stan")
    assert "qiec:capability:strict-scalar-division:objective" in refusal.value.kinds


@pytest.mark.parametrize(
    ("x", "reached"),
    [
        (-2.0, [(-2, 0)]),
        (-6.0, [(-6, -4), (-6, 0)]),
        (0.0, [(0, 2), (0, 6), (0, 0)]),
    ],
)
def test_partial_quotients_execute_in_shot_order_and_before_the_adjoints(
    x,
    reached,
    monkeypatch,
):
    compiled = _compile(_module())
    reference = _module(_REFERENCE)
    strict = machine.IMPLEMENTATIONS["strict_div_real"]
    seen = []

    def observe(domain, numerator, denominator):
        seen.append((float(numerator), float(denominator)))
        return strict(domain, numerator, denominator)

    monkeypatch.setattr(
        machine,
        "IMPLEMENTATIONS",
        {**machine.IMPLEMENTATIONS, "strict_div_real": observe},
    )
    with pytest.raises(ExecutionFailure, match="qiec-forward-division-domain"):
        _value(compiled, (x,))
    assert seen == reached
    with pytest.raises(ValueError, match="qiec-forward-division-domain"):
        _emitted(compiled)(x)
    with pytest.raises(ExecutionFailure, match="zero"):
        _value(reference, (x,))
    if x == 0:
        # Cancelling x in the ordinary output would silently admit 3 here.
        assert (x + 6) / (x + 2) == 3


def test_skipped_call_does_not_execute_partial_shots_or_join():
    source = (
        _SOURCE
        + f"""
define gated(active : Bool, x : Real) : {_ANSWER} !{{}} =
    if active then
        let result <- objective(x)
        return result
    else
        return (7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
"""
    )
    selected = _module(source)
    owners = {entry.name: entry for entry in selected.computations}
    compiled = _compile(selected.with_(computations=(owners["objective"],), entries=()))
    wrapped = compiled.with_(computations=(*compiled.computations, owners["gated"]))
    validate_module(wrapped)
    emitted = _emitted(wrapped, "gated")
    assert (
        _value(wrapped, (False, 0.0), "gated") == emitted(False, 0.0) == (7, *(0,) * 8)
    )
    with pytest.raises(ExecutionFailure, match="qiec-forward-division-domain"):
        _value(wrapped, (True, 0.0), "gated")
    with pytest.raises(ValueError, match="qiec-forward-division-domain"):
        emitted(True, 0.0)


def test_reversing_the_noncommutative_join_refuses_the_checked_projection():
    reversed_source = _module(
        _SOURCE.replace("div(4, left, right)", "div(4, right, left)")
    )
    validate_module(reversed_source)
    with pytest.raises(
        KernelError, match="must join its shot results in order"
    ) as error:
        _compile(reversed_source)
    assert error.value.code == "qiec-reverse-multishot-shape"
    reversed_reference = _module(
        _REFERENCE.replace("return left / right", "return right / left")
    )
    actual = exact_gradient(reversed_reference, "objective", (2,))
    assert (actual.value, *actual.gradient) == (Fraction(1, 2), Fraction(1, 16))


def test_actual_same_primal_shot_merge_erases_both_internal_adjoint_paths(monkeypatch):
    source = _module(_SOURCE.replace("resume(6.0)", "resume(2.0)"))
    correct = _compile(source)
    expected = _analytic(2, second=2)
    assert _value(correct, (2.0,)) == _emitted(correct)(2.0) == expected
    discharge = reverse_diff.discharge_computation

    def collapse_join(owner, module):
        result = discharge(owner, module)

        def replace_join(term):
            if not isinstance(term, Bind):
                return term
            request = term.first.request
            if request.origin.resumption_path:
                return term.with_(then=replace_join(term.then))
            slot, left, _ = request.arguments
            wrong = request.with_(arguments=(slot, left, left))
            return term.with_(first=term.first.with_(request=wrong))

        return result.with_(body=replace_join(result.body))

    monkeypatch.setattr(reverse_diff, "discharge_computation", collapse_join)
    with pytest.raises(KernelError, match="changed an operand or source occurrence"):
        _compile(source)

    monkeypatch.setattr(reverse_diff, "_check_occurrence", lambda *_: None)
    mutant = _compile(source)
    actual = _value(mutant, (2.0,))
    assert actual == _emitted(mutant)(2.0) == (1, *(0,) * 7, 1)
    assert actual[:2] == expected[:2]
    assert actual[2:8] != expected[2:8]


def test_nonlinear_quotient_continuation_refuses_during_fork_discharge():
    wrong = _module(_SOURCE.replace("div resumes 1", "div resumes omega"))
    validate_module(wrong)
    with pytest.raises(
        KernelError, match="could resume its continuation more than once"
    ) as error:
        _compile(wrong)
    assert error.value.code == "qiec-reverse-multishot-shape"
