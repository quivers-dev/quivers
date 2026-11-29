"""Check an explicit output-only shared stage against actual closed QVR."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    REAL,
    EffectDerivativeRequest,
    ExactJvp,
    LiteralValue,
    Rational,
    Return,
    dumps,
    loads,
    run_named,
    specialize_shared_fork,
)
from quivers.qiec import effect_plan
from tests.qiec.test_shared_continuation import _source

_POINT = (Fraction(1, 8), Fraction(3, 16))
_DIRECTION = (Fraction(-2), Fraction(3))


def _growth_source():
    # Unscaled dyadic shifts avoid the exact scalar coefficient limit at
    # depth ten while retaining the same full nonlinear shot tree.
    return _source(10).replace("0.5 * x", "x")


def _effect(source):
    return Compiler(parse(source), module_name="shared-output-growth").effect_plan(
        "subject"
    )


def _oracle(depth, x, base, dx, dbase):
    if not depth:
        return (x + base + 2) / 8, (dx + dbase) / 8
    lv, ld = _oracle(depth - 1, x - Fraction(1, 4), base, dx, dbase)
    rv, rd = _oracle(depth - 1, x + Fraction(1, 4), base, dx, dbase)
    return lv * (1 + rv) / 2, (ld * (1 + rv) + lv * rd) / 2


@pytest.fixture(scope="module")
def growth_plan():
    return _effect(_growth_source())


def test_output_fallback_keeps_actual_receipt_bytes_and_native_addresses(growth_plan):
    plan = growth_plan
    source = plan.bundle.module
    ordinary = plan.discharge
    stage = plan.stages
    assert ordinary.module is source
    assert len(stage) == 1 and stage[0].stage == "reference"
    assert stage[0].obstacle.kind == "growth"
    existing_jvp = plan.check_jvp(_POINT, _DIRECTION)
    expected = ExactJvp(*_oracle(10, *_POINT, *_DIRECTION))
    assert existing_jvp.source == existing_jvp.staged == expected

    # These canonical observations describe their own export targets.
    targets = {target: plan.target_evidence(target) for target in ("pyro", "stan")}
    derivative = EffectDerivativeRequest(
        target="pyro",
        arguments=tuple(map(Rational.of, _POINT)),
        direction=tuple(map(Rational.of, _DIRECTION)),
    )
    derivative_before = dumps(plan.target_derivative_evidence(derivative))
    assert targets["pyro"].projection == "source"
    assert targets["stan"].projection is None

    check = plan.check_output_jvp(_POINT, _DIRECTION, max_terms=71, max_shots=2046)
    residual = check.shared_fork
    assert check.stage == "shared-fork" and residual is not None
    assert check.ordinary_growth == stage[0].obstacle
    assert residual.source_digest == sha256(dumps(source).encode("utf-8")).hexdigest()
    assert residual.module is not source and residual.computation == plan.computation
    comparison = check.comparison
    assert (
        comparison.computation,
        comparison.arguments,
        comparison.direction,
    ) == (plan.computation, _POINT, _DIRECTION)
    assert comparison.source == comparison.staged == expected
    assert comparison.status == "checked"

    point = tuple(map(float, _POINT))
    original = run_named(source, "subject", point)
    projected = run_named(loads(dumps(residual.module)), "subject", point)
    assert float(original.value) == pytest.approx(float(expected.value), rel=1e-13)
    assert float(projected.value) == pytest.approx(float(expected.value), rel=1e-13)
    original_keys = tuple(
        event.detail["address"]
        for event in original.trace
        if event.event == "operation.requested"
    )
    assert len(set(map(repr, original_keys))) == len(original_keys) == 1023
    assert tuple(dict.fromkeys(key[0] for key in original_keys)) == tuple(
        map(str, residual.sites)
    )
    generated = set(map(str, residual.companions))
    calls = [
        event.detail["serial"]
        for event in projected.trace
        if event.event == "call.entered" and event.detail["callee"] in generated
    ]
    assert len(calls) == len(set(calls)) == 2046
    assert all(event.event != "operation.requested" for event in projected.trace)

    assert plan.discharge is ordinary and plan.stages is stage
    assert plan.check_jvp(_POINT, _DIRECTION) == existing_jvp
    for target, original_receipt in targets.items():
        assert dumps(plan.target_evidence(target)) == dumps(original_receipt)
        assert (
            plan.verify_target_evidence(loads(dumps(original_receipt)))
            == original_receipt
        )
    assert dumps(plan.target_derivative_evidence(derivative)) == derivative_before
    assert (
        dumps(
            plan.verify_target_derivative_evidence(
                loads(derivative_before), request=derivative
            )
        )
        == derivative_before
    )


@pytest.mark.parametrize(
    ("budget", "message"),
    [
        ({"max_terms": 70}, "needs 71 retained terms"),
        ({"max_shots": 2045}, "exceeds 2045 dynamic shots"),
    ],
)
def test_growth_resource_refusal_does_not_claim_a_staged_observation(
    growth_plan, budget, message
):
    output = growth_plan.check_output_jvp(_POINT, _DIRECTION, **budget)
    assert output.stage is None and output.shared_fork is None
    assert output.ordinary_growth.kind == "growth"
    assert output.comparison.source == ExactJvp(*_oracle(10, *_POINT, *_DIRECTION))
    assert output.comparison.staged is None
    assert output.comparison.status == "unresolved"
    reason = output.comparison.staged_obstacle
    assert reason.startswith("qiec:shared-fork:limit: ") and message in reason


def test_real_growth_outside_the_straight_suffix_fragment_is_named():
    statement = "        return (state_9 + base + 2.0) / 8.0"
    source = """\
define finish(x : Real, base : Real) : Real !{} =
    return (x + base + 2.0) / 8.0

""" + _growth_source().replace(statement, "        finish(state_9, base)")
    plan = _effect(source)
    assert plan.discharge.obstacle("subject").kind == "growth"
    output = plan.check_output_jvp(_POINT, _DIRECTION)
    assert output.stage is None and output.shared_fork is None
    assert output.comparison.source == ExactJvp(*_oracle(10, *_POINT, *_DIRECTION))
    assert output.comparison.staged is None
    assert output.comparison.status == "unresolved"
    assert output.comparison.staged_obstacle.startswith("qiec:shared-fork:scope: ")


def test_growth_receipt_is_rechecked_and_ordinary_stage_is_preserved(growth_plan):
    shallow = _effect(_source(2))
    ordinary = shallow.check_output_jvp(_POINT, _DIRECTION)
    assert ordinary.stage == "ordinary"
    assert ordinary.ordinary_growth is None and ordinary.shared_fork is None
    assert ordinary.comparison == shallow.check_jvp(_POINT, _DIRECTION)

    invented = replace(
        shallow,
        discharge=shallow.discharge.with_(obstacles=growth_plan.discharge.obstacles),
    )
    hidden = replace(growth_plan, discharge=growth_plan.discharge.with_(obstacles=()))
    for plan in (invented, hidden):
        with pytest.raises(ValueError, match="growth obstacle differs"):
            plan.check_output_jvp(_POINT, _DIRECTION)


def test_selected_graph_can_exhaust_its_own_evaluation_fuel(growth_plan):
    output = growth_plan.check_output_jvp(_POINT, _DIRECTION, fuel=1)
    assert output.stage == "shared-fork"
    assert output.shared_fork is not None
    assert output.comparison.status == "unresolved"
    assert output.comparison.source_obstacle and output.comparison.staged_obstacle


def test_output_comparison_evaluates_the_actual_companion(growth_plan, monkeypatch):
    def wrong_projection(module, computation, **bounds):
        checked = specialize_shared_fork(module, computation, **bounds)
        leaf = checked.companions[-1]
        wrong_body = Return(value=LiteralValue(value=0.0, type=REAL))
        changed = checked.module.with_(
            computations=tuple(
                item.with_(body=wrong_body) if item.id == leaf else item
                for item in checked.module.computations
            )
        )
        return replace(checked, module=changed)

    monkeypatch.setattr(effect_plan, "specialize_shared_fork", wrong_projection)
    output = growth_plan.check_output_jvp(_POINT, _DIRECTION)
    assert output.stage == "shared-fork"
    assert output.comparison.source == ExactJvp(*_oracle(10, *_POINT, *_DIRECTION))
    assert output.comparison.staged == ExactJvp(Fraction(0), Fraction(0))
    assert output.comparison.status == "refuted"


def test_growth_in_a_callee_does_not_select_a_new_root_stage():
    source = (
        _growth_source()
        + """
define outer(x : Real, base : Real) : Real !{} =
    subject(x, base)
"""
    )
    plan = Compiler(parse(source), module_name="shared-output-growth").effect_plan(
        "outer"
    )
    assert plan.discharge.obstacle("subject").kind == "growth"
    assert plan.discharge.obstacle("outer") is None
    output = plan.check_output_jvp(_POINT, _DIRECTION)
    assert output.stage == "ordinary" and output.shared_fork is None
    assert output.ordinary_growth is None
    assert output.comparison == plan.check_jvp(_POINT, _DIRECTION)
