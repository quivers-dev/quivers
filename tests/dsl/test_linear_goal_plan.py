"""The native linear goal uses the same typed span plan it reports."""

import pytest
import torch

from quivers.qiec import DeductionLinearGoal, dumps, loads, run_program
from quivers.qiec.canonical import tensor_type
from quivers.qiec.contracts import (
    SPECTRAL_RADIUS_BELOW_ONE,
    ComplexityClaim,
    Control,
    DerivativeSemantics,
    Exact,
    LinearCyclic,
    OccurrenceId,
    Phase,
    Rational,
    Weight,
    WorkReport,
    check_complexity,
)
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.kinds import NAT
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.types import INT, REAL, STRING, IndexLiteral
from quivers.stochastic.planning import SPAN_ALGORITHM, Plan, PlanRecord
from tests.dsl.test_checked_linear_deduction import CALL, SOURCE, _module


TWO_CATEGORIES = SOURCE.replace(
    "atoms span, S, seed", "atoms span, S, A, seed", 1
).replace(
    '        "seed" : S = seed #[learnable]',
    '        "seed" : S = seed #[learnable]\n        "seed" : A = seed #[learnable]',
    1,
)


def _run(module, tokens, logs, *, observer=None):
    return run_program(
        module,
        "exact",
        data={"sentence": tokens},
        sites={},
        parameters=dict(
            zip(
                ("Linear.lex.0", "Linear.lex.1", "Linear.rule.step:"),
                logs.unbind(),
                strict=True,
            )
        ),
        numbers=NumberDomain.of(logs),
        observer=observer,
    )


@pytest.mark.parametrize(
    ("start", "dtype"), (("S", torch.float64), (None, torch.float32))
)
def test_executed_chart_and_scalar_goal_have_distinct_exact_contracts(
    start, dtype, monkeypatch
):
    text = TWO_CATEGORIES
    if start is None:
        assert "[start=S, " in text
        text = text.replace("[start=S, ", "[", 1)
    module = _module(text + CALL)
    (handler,) = [
        item
        for item in module.handlers
        if isinstance(item.foreign, DeductionLinearGoal)
    ]
    descriptor = handler.foreign
    effect = next(effect for effect in module.effects if effect.ref == handler.effect)
    (operation,) = effect.operations
    selected = descriptor.plan
    assert selected.span is not None
    captured = []
    original_run = Plan.run

    def checked_run(self, axioms, weights, *, like):
        result = original_run(self, axioms, weights, like=like)
        captured.append((self.record, result.report(), tuple(result.values)))
        return result

    monkeypatch.setattr(Plan, "run", checked_run)
    logs = torch.tensor((0.3, 0.2, 0.4), dtype=dtype).log().requires_grad_()
    run = _run(module, ("seed",), logs)
    # A has one lexical occurrence. S repeats its unary step any number
    # of times, so its separate mass is 0.3/(1-0.4) = 0.5.
    selected_mass = 0.5 if start else 0.7
    expected_gradient = (1, 0, 2 / 3) if start else (5 / 7, 2 / 7, 10 / 21)
    torch.testing.assert_close(run.value.exp(), logs.new_tensor(selected_mass))
    torch.testing.assert_close(
        torch.autograd.grad(run.value, logs)[0], logs.new_tensor(expected_gradient)
    )

    (event,) = [
        entry.detail
        for entry in run.result.trace
        if entry.event == "deduction.linear_goal.plan"
    ]
    ((executed, measured, items),) = captured
    record = loads(event["plan"])
    assert (
        isinstance(record, PlanRecord)
        and record == executed
        and dumps(record) == event["plan"]
    )
    assert tuple(item.arguments for item in items) == ((0, 1, "A"), (0, 1, "S"))
    assert record.query.observable == Weight() and record.recursion == LinearCyclic()
    assert record.accuracy.guarantee == Exact()
    assert (
        record.accuracy.target.quantity == "least log mass of each derivable chart item"
    )
    assert record.accuracy.numerics.dtype == NumberDomain.of(logs).real
    assert record.accuracy.controls == (
        Control(name="max_closure_size", value=Rational.of(64)),
    )
    assert record.accuracy.gradient == DerivativeSemantics.implicit(
        SPECTRAL_RADIUS_BELOW_ONE
    )
    assert set(record.query.differentiate_with_respect_to) == {
        *descriptor.parameters,
        OccurrenceId.derive(selected.presentation.id, "lexicon", 0, 0),
        OccurrenceId.derive(selected.presentation.id, "lexicon", 0, 1),
    }
    assert event["handler"] == str(handler.id) and event["operation"] == str(
        operation.id
    )
    assert record.algorithm == SPAN_ALGORITHM and event["presentation"] == str(
        selected.presentation.id
    )
    assert event["observer"] == "full-span-goal-log-mass"
    assert event["goal"] == {
        "judgment": str(selected.span.family),
        "span": (0, 1),
        "start": start,
    }
    assert event["checked_closure_order"] == 4 and event["max_closure_size"] == 64
    assert event["chart_items"] == 2 and event["selected_items"] == (1 if start else 2)
    assert loads(event["output_type"]) == handler.output_type
    assert loads(event["input_types"]) == (
        tensor_type(STRING, (IndexLiteral(value=1, sort=NAT),)),
        tensor_type(REAL, (IndexLiteral(value=3, sort=NAT),)),
        INT,
    )
    work = loads(event["chart_work"])
    assert isinstance(work, WorkReport) and measured == work and work.star_pivots == 4
    bounds = loads(event["goal_complexity"])
    assert isinstance(bounds, ComplexityClaim)
    check_complexity(bounds)
    assert any(
        bound.phase == Phase.DIFFERENTIATION and bound.expression == "1 + G + W"
        for bound in bounds.bounds
    )


@pytest.mark.parametrize(
    ("tokens", "selected"), ((("seed", "missing"), 0), (("seed",), 1))
)
def test_absent_and_structurally_zero_goals_report_different_counts(tokens, selected):
    module = _module(TWO_CATEGORIES + CALL)
    logs = torch.tensor((0.0, 0.2, 0.4), dtype=torch.float64).log().requires_grad_()
    run = _run(module, tokens, logs)
    assert torch.isneginf(run.value)
    torch.testing.assert_close(
        torch.autograd.grad(run.value, logs)[0], torch.zeros_like(logs)
    )
    (event,) = [
        entry.detail
        for entry in run.result.trace
        if entry.event == "deduction.linear_goal.plan"
    ]
    assert event["selected_items"] == selected and event["chart_items"] == 2
    assert event["goal"]["span"] == (0, len(tokens))


@pytest.mark.parametrize(
    ("cap", "loop", "message"),
    ((3, 0.4, "above the declared maximum"), (64, 1.0, "diverges")),
)
def test_linear_refusals_have_no_success_report(cap, loop, message):
    module = _module(TWO_CATEGORIES + CALL.replace("64", str(cap)))
    logs = torch.tensor((0.3, 0.2, loop), dtype=torch.float64).log()
    observed = []
    with pytest.raises(ExecutionFailure, match=message):
        _run(module, ("seed",), logs, observer=observed.append)
    assert all(event.event != "deduction.linear_goal.plan" for event in observed)
