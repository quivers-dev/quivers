"""A checked reducer can report grouping already supplied keys."""

import math

import pytest
import torch

from quivers.core.laws import (
    DIVISION,
    PLUS_ASSOCIATIVE,
    PLUS_COMMUTATIVE,
    PLUS_UNIT,
    ZERO_SUM_FREE,
)
from quivers.dsl import loads as load_source
from quivers.qiec import (
    DeductionOutcomeGrouping,
    QiecModule,
    RuntimeConfiguration,
    RuntimeConstructor,
    RuntimeSelection,
    dumps,
    loads,
    run_named,
    run_program,
)
from quivers.qiec import deduction_outcomes
from quivers.qiec.contracts import GroupingRecord, Phase, check_complexity
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.program_runtime import foreign_handler_configuration
from tests.dsl.test_deduction_keys import GRAMMAR


SUPPLIED = """
define reduce_supplied(rows : Mix__classify__Outcomes, normalize : Bool) : Mix__classify__Outcomes !{} =
    handle Mix__classify__outcome_grouping with Mix__classify__group_outcomes in
        perform Mix__classify__outcome_grouping.group(rows, normalize)

define empty_supplied(normalize : Bool) : Mix__classify__Outcomes !{} =
    let rows = construct Mix__classify__outcome_end() as Mix__classify__Outcomes
    reduce_supplied(rows, normalize)

define supplied(a0 : Real, b : Real, a1 : Real, c : Real, a2 : Real, normalize : Bool) : Mix__classify__Outcomes !{} =
    let end = construct Mix__classify__outcome_end() as Mix__classify__Outcomes
    let last_key = construct Envelope(construct Truth(true) as Key) as Key
    let last = construct Mix__classify__outcome_entry(last_key, a2, end) as Mix__classify__Outcomes
    let ghost = construct Envelope(construct Number(2) as Key) as Key
    let fourth = construct Mix__classify__outcome_entry(ghost, c, last) as Mix__classify__Outcomes
    let middle_key = construct Envelope(construct Truth(true) as Key) as Key
    let third = construct Mix__classify__outcome_entry(middle_key, a1, fourth) as Mix__classify__Outcomes
    let number = construct Envelope(construct Number(1) as Key) as Key
    let second = construct Mix__classify__outcome_entry(number, b, third) as Mix__classify__Outcomes
    let first_key = construct Envelope(construct Truth(true) as Key) as Key
    let rows = construct Mix__classify__outcome_entry(first_key, a0, second) as Mix__classify__Outcomes
    reduce_supplied(rows, normalize)

export raw
export normalized
"""


@pytest.fixture(scope="module")
def checked():
    wire = dumps(load_source(GRAMMAR + SUPPLIED).qiec)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    (handler,) = [
        value
        for value in module.handlers
        if isinstance(value.foreign, DeductionOutcomeGrouping)
    ]
    runtime = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core",
                options={
                    "handlers": foreign_handler_configuration(
                        module, reached=frozenset({handler.id})
                    )
                },
            ),
        )
    )
    return module, handler, runtime


def _record(result, handler):
    ordinary, event = [
        entry
        for entry in result.trace
        if entry.event
        in {"deduction.grouped_outcomes", "deduction.grouped_outcomes.reduction"}
    ]
    assert ordinary.event == "deduction.grouped_outcomes"
    assert event.event == "deduction.grouped_outcomes.reduction"
    assert not any(
        entry.event == "deduction.grouped_outcomes.plan" for entry in result.trace
    )
    record = loads(event.detail["record"])
    assert (
        isinstance(record, GroupingRecord) and dumps(record) == event.detail["record"]
    )
    assert (
        record.handler == handler.id
        and record.operation == handler.clauses[0].operation
    )
    assert (
        record.row_type == handler.output_type
        and record.key_type == handler.foreign.key_type
    )
    assert (record.empty, record.entry) == (
        handler.foreign.empty,
        handler.foreign.entry,
    )
    (requested,) = [
        entry
        for entry in result.trace
        if entry.event == "operation.requested"
        and entry.detail["operation"] == str(record.operation)
    ]
    assert requested.sequence < ordinary.sequence < event.sequence
    assert event.detail["address"] == requested.detail["address"]
    assert event.detail["instance"] == requested.detail["instance"]
    assert tuple(
        ordinary.detail[field]
        for field in ("input_rows", "distinct_keys", "positive_rows", "normalized")
    ) == (
        record.input_rows,
        record.distinct_keys,
        record.positive_rows,
        record.normalized,
    )
    return record


@pytest.mark.parametrize("normalized", (False, True))
@pytest.mark.parametrize("collisions", (False, True))
def test_supplied_nested_keys_sum_occurrences_and_keep_first_key_order(
    checked, normalized, collisions, monkeypatch
):
    module, handler, runtime = checked
    if collisions:
        original_hash = RuntimeConstructor.__hash__
        key_type = handler.foreign.key_type

        def colliding_hash(value):
            return 0 if value.result_type == key_type else original_hash(value)

        monkeypatch.setattr(RuntimeConstructor, "__hash__", colliding_hash)
    logs = torch.tensor(
        (-math.inf, -0.7, -0.3, -math.inf, 0.2), dtype=torch.float64, requires_grad=True
    )
    result = run_named(
        module, "supplied", (*logs.unbind(), normalized), runtime=runtime
    )
    value = result.value
    weights = []
    names = {constructor.id: constructor.name for constructor in module.constructors}
    for expected in ("Truth", "Number"):
        assert (
            isinstance(value, RuntimeConstructor)
            and value.constructor == handler.foreign.entry
        )
        key, weight, value = value.fields
        assert names[key.constructor] == "Envelope"
        (content,) = key.fields
        assert names[content.constructor] == expected
        weights.append(weight)
    assert (
        isinstance(value, RuntimeConstructor)
        and value.constructor == handler.foreign.empty
    )
    actual = torch.stack(weights)

    # A has one zero occurrence and two positive occurrences. Its first
    # occurrence precedes B. Bool true and Int 1 have different nominal keys.
    log_a = torch.logaddexp(logs[2], logs[4])
    reference = torch.stack((log_a, logs[1]))
    p = (logs[2].detach() - log_a.detach()).exp()
    jacobian = torch.stack(
        (logs.new_tensor((0, 0, p, 0, 1 - p)), logs.new_tensor((0, 1, 0, 0, 0)))
    )
    if normalized:
        jacobian = jacobian - reference.detach().softmax(0) @ jacobian
        reference = reference - reference.logsumexp(0)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.stack(
            tuple(
                torch.autograd.grad(value, logs, retain_graph=True)[0]
                for value in actual
            )
        ),
        jacobian,
    )
    record = _record(result, handler)
    assert (record.input_rows, record.distinct_keys, record.positive_rows) == (5, 3, 2)
    required = {requirement.law for requirement in record.requirements()}
    additive = {PLUS_ASSOCIATIVE, PLUS_COMMUTATIVE, PLUS_UNIT, ZERO_SUM_FREE}
    assert required == (additive | {DIVISION} if normalized else additive)
    assert required <= {claim.law for claim in record.claims}
    check_complexity(record.complexity)
    phase_times = {
        bound.phase: bound.expression
        for bound in record.complexity.bounds
        if bound.resource == "time"
    }
    shift = " + H" if normalized else ""
    assert phase_times[Phase.EXECUTION] == "1 + N + S" + shift
    assert phase_times[Phase.DIFFERENTIATION] == "1 + N + D" + shift
    assert all(
        entry.detail.get("computation") not in {"Mix__outcomes", "classify"}
        for entry in result.trace
    )


def test_empty_support_only_has_a_raw_record_and_untraced_execution_is_lazy(
    checked, monkeypatch
):
    module, handler, runtime = checked
    result = run_named(module, "empty_supplied", (False,), runtime=runtime)
    assert (
        isinstance(result.value, RuntimeConstructor)
        and result.value.constructor == handler.foreign.empty
    )
    empty = _record(result, handler)
    assert (empty.input_rows, empty.distinct_keys, empty.positive_rows) == (0, 0, 0)
    all_zero = (-math.inf,) * 5
    result_zero = run_named(module, "supplied", (*all_zero, False), runtime=runtime)
    zero = _record(result_zero, handler)
    assert result_zero.value == result.value
    assert (zero.input_rows, zero.distinct_keys, zero.positive_rows) == (5, 3, 0)
    for computation, rows in (("empty_supplied", ()), ("supplied", all_zero)):
        seen = []
        with pytest.raises(ExecutionFailure, match="without positive goal mass"):
            run_named(
                module,
                computation,
                (*rows, True),
                runtime=runtime,
                observer=seen.append,
            )
        assert not any(
            entry.event.startswith("deduction.grouped_outcomes") for entry in seen
        )

    def forbidden(*args, **kwargs):
        pytest.fail("untraced reduction must not construct its report")

    monkeypatch.setattr(deduction_outcomes, "grouping_record_trace", forbidden)
    plain = run_named(
        module, "empty_supplied", (False,), runtime=runtime, record_trace=False
    )
    assert plain.trace == () and plain.value == result.value


def test_named_key_plan_keeps_its_existing_event(checked):
    module, _, _ = checked
    run = run_program(
        module, "raw", data={"sentence": ("x", "y"), "yes": 0.8, "no": 0.3}, sites={}
    )
    events = [event.event for event in run.result.trace]
    assert (
        events.count("deduction.grouped_outcomes")
        == events.count("deduction.grouped_outcomes.plan")
        == 1
    )
    assert "deduction.grouped_outcomes.reduction" not in events
