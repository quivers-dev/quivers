"""A settlement trace exposes the checked stop, including a refused value."""

import pytest
import torch

from quivers.qiec import deduction_item, dumps, loads, run_deduction
from quivers.qiec.contracts import (
    NOT_DIFFERENTIATED,
    AccuracyContract,
    AccuracyReport,
    Completed,
    ContractField,
    ContractNotMet,
    ControlReached,
    Exact,
    FailurePolicy,
    Heuristic,
    Unestablished,
)
from quivers.qiec.foreign import Settlement
from quivers.qiec.numbers import host_value
from tests.dsl.test_checked_linear_deduction import SOURCE, _module


LINEAR = SOURCE.split("deduction Branching", 1)[0]
FINITE = LINEAR.replace("atoms span, S, seed", "atoms span, S, A, seed").replace(
    "span(I, J, S) |- span(I, J, S)", "span(I, J, A) |- span(I, J, A)"
)
BOOLEAN = """\
import std.semiring

object Term : FinSet 2

deduction Cycle[S = std.semiring.Boolean] : Term -> Term [start=A]
    atoms A
    rule loop : A |- A
"""


def _report(module, trace, name):
    (event,) = [item for item in trace if item.event == "deduction.settlement"]
    detail = event.detail
    handler = next(item for item in module.handlers if item.name == f"{name}.settle")
    assert isinstance(handler.foreign, Settlement)
    assert detail["handler"] == str(handler.id)
    assert loads(detail["semiring"]) == handler.foreign.semiring
    (clause,) = handler.clauses
    assert detail["operation"] == str(clause.operation)
    (request,) = [
        item
        for item in trace
        if item.event == "operation.requested"
        and item.detail["operation"] == detail["operation"]
    ]
    (handled,) = [
        item
        for item in trace
        if item.event == "operation.handled"
        and item.detail["operation"] == detail["operation"]
    ]
    assert request.sequence < handled.sequence < event.sequence
    assert (
        request.detail["instance"] == handled.detail["instance"] == detail["instance"]
    )
    assert request.detail["address"] == detail["address"]
    assert detail["address"][0] == detail["site"]
    assert handled.detail["handler"] == handler.name and handled.detail["grade"] == "1"
    contract = loads(detail["contract"])
    report = loads(detail["report"])
    assert (
        isinstance(contract, AccuracyContract) and dumps(contract) == detail["contract"]
    )
    assert isinstance(report, AccuracyReport) and dumps(report) == detail["report"]
    assert report.attainment.derivative == NOT_DIFFERENTIATED and not report.work
    return detail, contract, report


def test_structural_exhaustion_records_the_completed_accuracy():
    module = _module(FINITE)
    logs = torch.tensor((0.1, 0.99), dtype=torch.float64).log().requires_grad_()
    parameters = {"Linear.lex.0": logs[0], "Linear.rule.step:": logs[1]}
    run = run_deduction(
        module, "Linear", tokens=("seed",), parameters=parameters, record_trace=True
    )
    # The cycle has category A, which the lexical input never derives.
    # The only proof of the selected category S is its lexical occurrence.
    torch.testing.assert_close(run.weight, logs[0])
    torch.testing.assert_close(
        torch.autograd.grad(run.weight, logs)[0], logs.new_tensor((1, 0))
    )
    detail, contract, report = _report(module, run.result.trace, "Linear")
    assert contract.on_failure is FailurePolicy.REFUSE
    assert detail["certified"] is True and detail["iterate_residual"] == 0
    assert isinstance(report.stop, Completed) and report.attainment.guarantee == Exact()
    assert not report.unmet


def test_exact_boolean_cycle_records_a_completed_stop_without_weight_claims():
    module = _module(BOOLEAN)
    arguments = {
        "axioms": (deduction_item(module, "Cycle", "A"),),
        "axiom_weights": (True,),
    }
    plain = run_deduction(module, "Cycle", **arguments)
    assert host_value(plain.weight) is True and plain.result.trace == ()
    seen = []
    run = run_deduction(module, "Cycle", **arguments, observer=seen.append)
    assert host_value(run.weight) is True and run.result.trace == ()
    detail, _, report = _report(module, seen, "Cycle")
    assert detail["certified"] is True and detail["iterate_residual"] == 0
    assert report.attainment.guarantee == Exact() and isinstance(report.stop, Completed)


def test_small_residual_keeps_heuristic_stop_under_both_failure_policies():
    module = _module(LINEAR)
    logs = torch.tensor((0.1, 0.99), dtype=torch.float64).log().requires_grad_()
    parameters = {"Linear.lex.0": logs[0], "Linear.rule.step:": logs[1]}
    run = run_deduction(
        module,
        "Linear",
        tokens=("seed",),
        parameters=parameters,
        record_trace=True,
        on_failure=FailurePolicy.RETURN_UNESTABLISHED,
    )
    assert isinstance(run.weight, Unestablished)
    a, r = logs.exp().unbind()
    current = (a * sum(r**height for height in range(7))).log()
    previous = (a * sum(r**height for height in range(6))).log()
    before_previous = (a * sum(r**height for height in range(5))).log()
    assert float((previous - before_previous).detach()) > 0.15
    assert float((current - previous).detach()) < 0.15
    exact = (a / (1 - r)).log()
    assert float((exact - current).detach()) > 2.0
    torch.testing.assert_close(run.weight.value, current)
    torch.testing.assert_close(
        torch.autograd.grad(run.weight.value, logs)[0],
        torch.autograd.grad(current, logs)[0],
    )
    detail, contract, report = _report(module, run.result.trace, "Linear")
    assert contract.on_failure is FailurePolicy.RETURN_UNESTABLISHED
    assert contract.guarantee == Exact() and report == run.weight.report
    assert detail["certified"] is False and detail["iterate_residual"] == pytest.approx(
        float((current - previous).detach())
    )
    assert isinstance(report.attainment.guarantee, Heuristic)
    assert (
        isinstance(report.stop, ControlReached) and report.stop.control == "tolerance"
    )
    assert float(report.stop.value.fraction) == detail["iterate_residual"]
    assert report.unmet == (ContractField.GUARANTEE,)

    seen = []
    with pytest.raises(ContractNotMet) as refused:
        run_deduction(
            module,
            "Linear",
            tokens=("seed",),
            parameters=parameters,
            observer=seen.append,
        )
    refused_detail, refused_contract, refusal = _report(module, seen, "Linear")
    assert refused_contract == contract.with_(on_failure=FailurePolicy.REFUSE)
    assert refusal == refused.value.report == report
    assert refused_detail["iterate_residual"] == detail["iterate_residual"]
