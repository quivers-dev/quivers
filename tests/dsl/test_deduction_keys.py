"""Typed outcome keys preserve mass without revisiting chart proofs."""

from __future__ import annotations

import math

import pytest
import torch

from quivers.core.algebras import LOG_PROB
from quivers.dsl import loads as load_source
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.dsl.qiec_tooling import target_diagnostics
from quivers.qiec import deduction_outcomes
from quivers.qiec.checking import KernelError
from quivers.qiec.contracts import (
    Acyclic,
    DerivativeSemantics,
    Exact,
    NoRetention,
    Outcome,
    Phase,
    ResourceBudget,
    check_admissible,
    check_complexity,
)
from quivers.qiec.execution import (
    ExecutionFailure,
    RuntimeConfiguration,
    RuntimeSelection,
    run_named,
)
from quivers.qiec.foreign import DeductionOutcomeGrouping
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.program_runtime import (
    PARAMS_HANDLER,
    foreign_handler_configuration,
    joint_module,
    program_entry,
    run_program,
    static_arguments_for,
)
from quivers.qiec.serialization import dumps, loads
from quivers.qiec.terms import Bind, Local, Return, Var
from quivers.qiec.types import BOOL, REAL
from quivers.stochastic.planning import PlanRecord
from quivers.transpile import UnsupportedConstruct, transpile


GRAMMAR = """\
object Token : FinSet 2
object Result : Real 1

deduction Mix : Token -> Token
    atoms span, A, B, C, D, E, F, S, T, U, same, other, lex
    rule first : span(I, K, A, lex), span(K, J, D, lex) |- span(I, J, S, same)
    rule second : span(I, K, B, lex), span(K, J, D, lex) |- span(I, J, S, same)
    rule third : span(I, K, C, lex), span(K, J, D, lex) |- span(I, J, T, same)
    rule fourth : span(I, K, E, lex), span(K, J, D, lex) |- span(I, J, S, other)
    rule ghost : span(I, K, F, lex), span(K, J, D, lex) |- span(I, J, U, other)
    lexicon
        "x" : A = lex #[learnable]
        "x" : B = lex #[learnable]
        "x" : C = lex #[learnable]
        "x" : E = lex #[learnable]
        "x" : F = lex #[learnable]
        "y" : D = lex

family Key : Type
    constructor Truth : Bool -> Key
    constructor Number : Int -> Key
    constructor Envelope : Key -> Key

define classify(item : Mix.Item) : Key !{} =
    let truth = (Truth(true) : Key)
    let agreement = (Envelope(truth) : Key)
    let text <- Mix.show(item)
    if text == "span(0,2,S,same)" then
        return agreement
    else
        if text == "span(0,2,T,same)" then
            return agreement
        else
            if text == "span(0,2,S,other)" then
                let number = (Number(1) : Key)
                return (Envelope(number) : Key)
            else
                let number = (Number(2) : Key)
                return (Envelope(number) : Key)

define response(key : Key, yes : Real, no : Real) : Real !{} =
    case key motive => Real
        Truth(value) =>
            return yes
        Number(value) =>
            if value == 1 then
                return no
            else
                return 0.0
        Envelope(value) =>
            let rate <- response(value, yes, no)
            return rate

define mass(rows : Mix.classify.Outcomes, yes : Real, no : Real) : Real !{} =
    case rows motive => Real
        Mix.classify.outcome_end =>
            return 0.0
        Mix.classify.outcome_entry(key, weight, tail) =>
            let rate <- response(key, yes, no)
            let rest <- mass(tail, yes, no)
            return exp(weight) * rate + rest

program normalized : Token -> Result
    let readings = parse_normalized_outcomes(Mix, sentence, classify)
    let likelihood <- mass(readings, yes, no)
    score response = log(likelihood)
    return response

program raw : Token -> Result
    let readings = parse_outcomes(Mix, sentence, classify)
    let answer <- mass(readings, yes, no)
    return answer
"""


def test_packed_goals_map_once_then_group_and_normalize_exact_typed_keys() -> None:
    compiled = load_source(GRAMMAR + "\nexport normalized\nexport raw\n")
    data = {"sentence": ("x", "y"), "yes": 0.8, "no": 0.3}
    public = compiled.run("normalized", data=data)
    assert public.log_joint == pytest.approx(math.log((3 * 0.8 + 0.3) / 5))
    module = compiled.qiec
    assert isinstance(module, QiecModule)
    restored = loads(dumps(module))
    assert isinstance(restored, QiecModule)
    assert restored == module

    weights = torch.tensor(
        [-0.2, -1.1, -0.6, -0.1, -math.inf], dtype=torch.float64, requires_grad=True
    )
    rates = torch.tensor([0.8, 0.3], dtype=weights.dtype, requires_grad=True)
    parameters = {f"Mix.lex.{i}": weight for i, weight in enumerate(weights.unbind())}
    result = run_program(
        restored,
        "normalized",
        data={**data, "yes": rates[0], "no": rates[1]},
        sites={},
        parameters=parameters,
    )
    proof_rates = rates[[0, 0, 0, 1]].log()
    expected = torch.logsumexp(weights[:4] + proof_rates, 0) - torch.logsumexp(
        weights[:4], 0
    )
    torch.testing.assert_close(result.log_joint, expected, atol=1e-12, rtol=1e-12)
    for actual, reference in zip(
        torch.autograd.grad(result.log_joint, (weights, rates)),
        torch.autograd.grad(expected, (weights, rates)),
        strict=True,
    ):
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)

    # Two proofs of the same goal share its key computation. Distinct S
    # and T goals still require calls, and the zero ghost goal needs none.
    calls = [
        event.detail["computation"]
        for event in result.result.trace
        if event.event == "call.entered"
        and event.detail["computation"] in ("Mix.$outcomes", "classify")
    ]
    assert calls == ["Mix.$outcomes", "classify", "classify", "classify"]
    _assert_grouping_trace(result, normalized=True)
    (plan_event,) = [
        event
        for event in result.result.trace
        if event.event == "deduction.grouped_outcomes.plan"
    ]
    assert plan_event.detail["normalized"] is True
    for yes, no, oracle in (
        (1.0, 0.0, weights[:3].exp().sum()),
        (0.0, 1.0, weights[3].exp()),
        (1.0, 1.0, weights[:4].exp().sum()),
    ):
        raw = run_program(
            restored,
            "raw",
            data={**data, "yes": yes, "no": no},
            sites={},
            parameters=parameters,
        )
        assert isinstance(raw.value, torch.Tensor)
        torch.testing.assert_close(raw.value, oracle, atol=1e-12, rtol=1e-12)
        _assert_grouping_trace(raw, normalized=False)

        torch.testing.assert_close(
            torch.autograd.grad(raw.value, weights)[0],
            torch.autograd.grad(oracle, weights)[0],
            atol=1e-12,
            rtol=1e-12,
        )
        (report,) = [
            event
            for event in raw.result.trace
            if event.event == "deduction.grouped_outcomes.plan"
        ]
        (cascade,) = [
            event
            for event in raw.result.trace
            if event.event == "deduction.grouped_outcomes"
        ]
        assert cascade.sequence < report.sequence
        by_name = {
            computation.name: computation for computation in restored.computations
        }
        key = by_name["classify"]
        mapper = by_name["Mix.classify.map_outcomes"]
        wrapper = by_name["Mix.classify.key_outcomes"]
        request = wrapper.body.then.computation.request
        record = loads(report.detail["plan"])
        assert isinstance(record, PlanRecord)
        assert dumps(record) == report.to_data()["detail"]["plan"]
        assert tuple(report.detail[name] for name in ("key", "mapper", "wrapper")) == (
            str(key.id),
            str(mapper.id),
            str(wrapper.id),
        )
        assert report.detail["site"] == str(request.origin.origin.site_id())
        assert report.detail["operation"] == str(request.operation)
        assert report.detail["handler"] == str(wrapper.body.then.handler)
        assert loads(report.detail["output_type"]) == wrapper.type.result
        assert loads(report.detail["key_type"]) == key.type.result
        assert loads(report.detail["derivative"]) == DerivativeSemantics()
        assert record.query.input_types == tuple(p.type for p in wrapper.parameters)
        assert record.query.observable == Outcome(key=key.id)
        assert str(record.query.presentation) == report.detail["presentation"]
        assert record.query.retention == record.retention == NoRetention()
        assert record.recursion == Acyclic() and record.joins == ()
        assert record.algorithm == cascade.detail["algorithm"]
        assert record.accuracy.guarantee == Exact()
        assert record.accuracy.budget == ResourceBudget()
        assert record.accuracy.numerics.dtype == "float64"
        assert record.accuracy.numerics.rounding is None
        assert record.algebra == LOG_PROB.subject
        check_admissible(
            record.query,
            record.recursion,
            record.accuracy,
            algebra=record.algebra,
            claims=record.claims,
        )
        assert {
            bound.phase: bound.expression
            for bound in record.complexity.bounds
            if bound.resource == "time"
        } == {
            Phase.CONSTRUCTION: "N + T",
            Phase.EXECUTION: "N + S",
            Phase.DIFFERENTIATION: "N + D",
            Phase.REFIT: "N + S + T + D",
        }
        check_complexity(record.complexity)


def test_typed_key_plan_uses_the_checked_request_owner_and_lazy_trace(monkeypatch):
    module = load_source(GRAMMAR + "\nexport raw\n").qiec
    assert isinstance(module, QiecModule)
    data = {"sentence": ("x", "y"), "yes": 0.8, "no": 0.3}
    wrapper = next(
        computation
        for computation in module.computations
        if computation.name == "Mix.classify.key_outcomes"
    )
    changed = wrapper.with_(
        body=Bind(
            binder=Local(name="extra_record", type=BOOL),
            first=Return(value=Var(local=wrapper.parameters[1])),
            then=wrapper.body,
        )
    )
    mutated = module.with_(
        computations=tuple(
            changed if comp.id == wrapper.id else comp for comp in module.computations
        )
    )
    validate_module(mutated)
    result = run_program(mutated, "raw", data=data, sites={})
    assert float(result.value) == pytest.approx(3 * 0.8 + 0.3)
    events = [event.event for event in result.result.trace]
    assert events.count("deduction.grouped_outcomes") == 1
    assert "deduction.grouped_outcomes.plan" not in events

    def forbidden(*args, **kwargs):
        pytest.fail("unobserved execution must not inspect the nominal key route")

    monkeypatch.setattr(deduction_outcomes, "key_plan_trace", forbidden)
    extended, entry_name = joint_module(module, "raw")
    entry = program_entry(module, "raw")
    handlers = foreign_handler_configuration(module)
    handlers[PARAMS_HANDLER] = {"kind": "param", "values": {}}
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    plain = run_named(
        extended,
        entry_name,
        tuple(data[parameter.name] for parameter in entry.parameters),
        static_arguments=static_arguments_for(entry, data, ()),
        runtime=runtime,
        record_trace=False,
    )
    assert plain.trace == ()
    assert float(plain.value[0]) == pytest.approx(3 * 0.8 + 0.3)


def _assert_grouping_trace(run, *, normalized: bool) -> None:
    (packed, grouped) = [
        event
        for event in run.result.trace
        if event.event in {"deduction.outcomes", "deduction.grouped_outcomes"}
    ]
    assert packed.event == "deduction.outcomes"
    assert (packed.detail["key"], packed.detail["normalized"]) == ("item", False)
    assert (packed.detail["goal_items"], packed.detail["positive_rows"]) == (4, 3)
    assert grouped.event == "deduction.grouped_outcomes"
    assert grouped.detail["observer"] == "weighted-typed-key-rows"
    assert grouped.detail["algorithm"] == "hash-grouped-structural-keys"
    assert grouped.detail["key_type"] == "Key"
    assert grouped.detail["normalized"] is normalized
    assert grouped.detail["input_rows"] == packed.detail["positive_rows"]
    assert grouped.detail["distinct_keys"] == grouped.detail["positive_rows"] == 2
    assert "key_hash_and_equality" in grouped.detail["unmeasured"]


def test_keyed_query_checks_empty_support_after_mapping() -> None:
    compiled = load_source(GRAMMAR + "\nexport normalized\nexport raw\n")
    data = {"sentence": ("missing",), "yes": 0.8, "no": 0.3}
    raw = compiled.run("raw", data=data)
    assert raw.value == 0.0
    (grouped,) = [
        event.detail
        for event in raw.result.trace
        if event.event == "deduction.grouped_outcomes"
    ]
    assert (
        grouped["input_rows"]
        == grouped["distinct_keys"]
        == grouped["positive_rows"]
        == 0
    )
    with pytest.raises(ExecutionFailure, match="without positive goal mass"):
        compiled.run("normalized", data=data)


@pytest.mark.parametrize(
    ("key_type", "key"), (("Bool", "true"), ("Int", "1"), ("String", '"one"'))
)
def test_keys_can_be_discrete_scalars(key_type: str, key: str) -> None:
    source = (
        GRAMMAR[: GRAMMAR.index("family Key")]
        + f"""\
define classify(item : Mix.Item) : {key_type} !{{}} =
    return {key}

define count(rows : Mix.classify.Outcomes) : Real !{{}} =
    case rows motive => Real
        Mix.classify.outcome_end =>
            return 0.0
        Mix.classify.outcome_entry(value, weight, tail) =>
            let rest <- count(tail)
            return 1.0 + rest

program groups : Token -> Result
    let readings = parse_outcomes(Mix, sentence, classify)
    let answer <- count(readings)
    return answer

export groups
"""
    )
    result = load_source(source).run("groups", data={"sentence": ("x", "y")})
    assert result.value == 1.0


def test_a_key_can_be_an_option_of_an_exact_type() -> None:
    """Goals are grouped by whether the option holds a value, and by which."""
    source = (
        "import std.data as D\n\n"
        + GRAMMAR[: GRAMMAR.index("family Key")]
        + """\
define classify(item : Mix.Item) : D.Option[Int] !{} =
    let text <- Mix.show(item)
    if text == "span(0,2,S,same)" then
        return D.Some(1)
    else
        if text == "span(0,2,S,other)" then
            return D.Some(2)
        else
            return D.None

define count(rows : Mix.classify.Outcomes) : Real !{} =
    case rows motive => Real
        Mix.classify.outcome_end =>
            return 0.0
        Mix.classify.outcome_entry(value, weight, tail) =>
            let rest <- count(tail)
            return 1.0 + rest

program groups : Token -> Result
    let readings = parse_outcomes(Mix, sentence, classify)
    let answer <- count(readings)
    return answer

export groups
"""
    )
    program = load_source(source)
    result = program.run("groups", data={"sentence": ("x", "y")})
    (grouped,) = [
        event.detail
        for event in result.result.trace
        if event.event == "deduction.grouped_outcomes"
    ]
    assert result.value == 3.0
    assert (grouped["input_rows"], grouped["distinct_keys"]) == (4, 3)
    module = program.qiec
    assert isinstance(module, QiecModule)
    assert loads(dumps(module)) == module


@pytest.mark.parametrize("held", ["Real", "D.Option[Real]"])
def test_a_key_cannot_be_an_option_of_an_inexact_type(held: str) -> None:
    source = (
        "import std.data as D\n\n"
        + GRAMMAR[: GRAMMAR.index("family Key")]
        + f"""\
define classify(item : Mix.Item) : D.Option[{held}] !{{}} =
    return D.None

program groups : Token -> Result
    let readings = parse_outcomes(Mix, sentence, classify)
    return 0.0

export groups
"""
    )
    with pytest.raises(QiecDiagnosticError, match="exact structural equality") as error:
        load_source(source)
    assert error.value.code == "qiec-type"


@pytest.mark.parametrize(
    ("source", "diagnostic", "code"),
    [
        (
            GRAMMAR.replace("sentence, classify", "sentence, missing"),
            "monomorphic",
            "qiec-deduction-outcomes",
        ),
        (
            GRAMMAR.replace("classify(item : Mix.Item)", "classify(item : Int)"),
            "taking one Mix.Item argument",
            "qiec-deduction-outcomes",
        ),
        (
            GRAMMAR.replace(
                "classify(item : Mix.Item) : Key", "classify(item : Mix.Item) : Real"
            ),
            "exact structural equality",
            "qiec-type",
        ),
        (
            GRAMMAR.replace("constructor Number : Int", "constructor Number : Real"),
            "exact structural equality",
            "qiec-type",
        ),
    ],
)
def test_typed_keys_refuse_unknown_incompatible_and_inexact_projectors(
    source: str, diagnostic: str, code: str
) -> None:
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as error:
        load_source(source)
    assert error.value.code == code


def test_a_closed_selector_cannot_hide_a_locally_handled_effect() -> None:
    declaration = """\
effect Probe
    inspect : Key -> Key

instance probe : Probe

handler unchanged for Probe : Key -> Key [coverage=total, forwards=none, implementation=authored]
    return key =>
        return key
    inspect(key : Key) resumes 1 =>
        resume(key)

define intercepted(key : Key) : Key !{} =
    handle probe with unchanged in
        let answer <- perform probe.inspect(key)
        return answer

"""
    source = GRAMMAR.replace(
        "define classify", declaration + "define classify"
    ).replace(
        "        return agreement\n",
        "        let result <- intercepted(agreement)\n        return result\n",
        1,
    )
    with pytest.raises(
        QiecDiagnosticError, match="'intercepted' installs an effect handler"
    ) as error:
        load_source(source)
    assert error.value.code == "qiec-deduction-outcomes"


def test_deserialized_reducer_checks_its_key_type() -> None:
    module = load_source(GRAMMAR + "\nexport raw\n").qiec
    assert isinstance(module, QiecModule)
    handlers = tuple(
        handler.with_(foreign=handler.foreign.with_(key_type=REAL))
        if isinstance(handler.foreign, DeductionOutcomeGrouping)
        else handler
        for handler in module.handlers
    )
    with pytest.raises(KernelError, match="exact structural equality"):
        validate_module(module.with_(handlers=handlers))


def test_typed_key_target_refusal_leaves_an_independent_export_available() -> None:
    source = (
        GRAMMAR
        + """\

program independent : Token -> Result
    let z <- sample Normal(loc=0.0, scale=1.0)
    return z
"""
    )
    active_source = source + "\nexport normalized\n"
    active = parse(active_source, file_path="typed_keys.qvr")
    checked = lower_qvr_to_qiec(active, file_path="typed_keys.qvr")
    diagnostic = next(
        item
        for item in target_diagnostics(checked, active, "stan")
        if item.code == "qiec:capability:deduction-outcomes:normalized"
    )
    assert (
        "parse_normalized_outcomes(" in active_source.splitlines()[diagnostic.line - 1]
    )
    with pytest.raises(UnsupportedConstruct, match="deduction-outcomes"):
        transpile(active, target="stan")
    independent = parse(source + "\nexport independent\n", file_path="typed_keys.qvr")
    checked = lower_qvr_to_qiec(independent, file_path="typed_keys.qvr")
    assert not any(
        ":deduction-outcomes:" in item.code
        for item in target_diagnostics(checked, independent, "stan")
    )
    assert b"normal" in transpile(independent, target="stan")
